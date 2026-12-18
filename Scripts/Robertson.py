import time                        # for profiling functions
import numpy as np                 # arrays, bincount/interp for the curve, the per-pixel radiance math
import skimage.color as skicol     # rgb2gray: luminance for the tone mapper


CLIP = 5  # within 5 levels of 0 or 255 counts as clipped (same rule as compute_hdr in Debevec.py)


def robertson_weights(clip=CLIP):
    """
    Robertson's weight: a Gaussian bump centred on mid-gray (127.5).
    clip=None gives the paper's weights as they are, so we can compare them with ours.

    The paper's version never reaches 0 (w(0) = w(255) = e^-4 ≈ 0.018). We set it to exactly 0
    for clipped values: Robertson also multiplies by t^2 (see robertson_radiance), so a blown-out
    pixel in the long exposure can still outvote a good one in the short exposure. On a fake camera
    with a known curve and exposures like our dorm room's (see synthetic_test), the paper's weights
    put the curve off by up to about 130%, and ours by up to 15%.
    """
    w = np.exp(-4 * (np.arange(256) - 127.5) ** 2 / 127.5 ** 2)
    if clip is not None:
        w[: clip + 1] = 0
        w[255 - clip:] = 0
    return w


ROBERTSON_W = robertson_weights()


def to_uint8(images):
    """
    Back to integer pixel values 0-255, because the curve I is indexed by pixel value.
    Floats in [0, 1] get scaled up, uint8 is returned as is.
    """
    images = np.asarray(images)
    if images.dtype == np.uint8:
        return images
    if np.issubdtype(images.dtype, np.floating) and images.max() <= 1:
        images = images * 255
    return np.clip(np.round(images), 0, 255).astype(np.uint8)


def sample_pixels(Z_full, n_samples=50_000, seed=0):
    """
    Picks n_samples random pixel locations and returns their values in every exposure.

    Like our Debevec fix, all three channels go into ONE curve: 3x the data, and gray stays gray.
    Returns Z: (P, 3 * n_samples), the value of sample j in exposure i.
    """
    rng = np.random.default_rng(seed)
    n_exp, n_rows, n_cols, _ = Z_full.shape
    sample = rng.choice(n_rows * n_cols, size=min(n_samples, n_rows * n_cols), replace=False)
    return Z_full.reshape(n_exp, -1, 3)[:, sample, :].reshape(n_exp, -1)


def robertson_response(Z, times, n_iter=50, tol=1e-8, weights=ROBERTSON_W):
    """
    Recover the inverse camera response I (pixel value -> exposure), Robertson et al. 2003.

    Params:
        Z: (P, N) uint8, Z[i, j] is the value of sample j in exposure i
        times: (P,) exposure times in seconds
        weights: w(z) for z = 0..255, ours by default, robertson_weights(None) for the paper's
    Returns:
        I with I[128] = 1, plus the change per iteration (to check convergence).

    The model is  I[Z_ij] = t_i * x_j + noise,  with x_j the unknown irradiance of sample j.
    We know neither I nor x, so we alternate between them. Each step is a weighted
    least-squares solve with the other one held fixed:
        1. x_j  = sum_i w(Z_ij) t_i I[Z_ij] / sum_i w(Z_ij) t_i^2
        2. I[m] = average of t_i x_j over every (i, j) where Z_ij = m
        3. rescale so that I[128] = 1 (the curve is only known up to a scale factor)
    It creeps along slowly after the first ~30 iterations, so we cap it at n_iter.
    """
    start = time.perf_counter()
    t = np.asarray(times, dtype=np.float64)[:, None]
    w = weights[Z]
    # drop samples that are clipped in every exposure: they say nothing about the curve
    keep = w.sum(axis=0) > 0
    Z, w = Z[:, keep], w[:, keep]

    I = np.arange(256) / 128.0  # start from a linear camera
    counts = np.bincount(Z.ravel(), minlength=256)
    seen = counts > 0
    history = []
    for _ in range(n_iter):
        # Step 1: best irradiance for every sample, given the current curve
        x = (w * t * I[Z]).sum(axis=0) / (w * t ** 2).sum(axis=0)

        # Step 2: best curve value for every pixel value, given the irradiances
        sums = np.bincount(Z.ravel(), weights=(t * x).ravel(), minlength=256)
        I_new = np.zeros(256)
        I_new[seen] = sums[seen] / counts[seen]
        # pixel values that never showed up in the samples: fill in from their neighbours
        I_new[~seen] = np.interp(np.flatnonzero(~seen), np.flatnonzero(seen), I_new[seen])

        # Step 3: fix the scale
        I_new /= I_new[128]

        change = np.mean((I_new - I) ** 2)
        history.append(change)
        I = I_new
        if change < tol:
            break

    print(f"robertson_response: {time.perf_counter() - start:.4f} seconds, {len(history)} iterations")
    return I, history


def robertson_radiance(Z_full, times, I, weights=ROBERTSON_W):
    """
    Build the radiance map from aligned uint8 exposures Z_full (P, H, W, 3), using curve I.

    Same estimator as step 1 of robertson_response, run on every pixel:
        X = sum_i w t_i I[Z_i] / sum_i w t_i^2
    The t_i^2 is Robertson's noise model: a longer exposure collected more light, so its
    measurement is more reliable and counts for more. (Debevec just uses w.)

    Lessons from Debevec (see "Issues and our changes" in the Readme) that we reuse here:
      - shared weights: a pixel's weight in an exposure is its *worst* channel's weight,
        so R, G and B always come from the same mix of exposures (no colour speckles).
        If some channel is clipped in every exposure that leaves no weight at all, so for
        those pixels we fall back to each channel's own weights.
      - a channel that is clipped in every exposure gets I[255] / t_shortest (at least as
        bright as the fastest shot can record), or I[0] / t_longest if it's black everywhere.
    """
    start = time.perf_counter()
    times = np.asarray(times, dtype=np.float64)
    i_short = np.argmin(times)
    I32 = I.astype(np.float32)
    W32 = np.asarray(weights, dtype=np.float32)
    shape = Z_full.shape[1:]
    num_shared, den_shared = np.zeros(shape, np.float32), np.zeros(shape[:-1] + (1,), np.float32)
    num_own, den_own = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    # one exposure at a time, so we never hold P full-size float copies in memory
    for Z, t in zip(Z_full, times):
        w = W32[Z]
        w_shared = w.min(axis=-1, keepdims=True)
        tI = np.float32(t) * I32[Z]
        num_shared += w_shared * tI
        den_shared += w_shared * np.float32(t * t)
        num_own += w * tI
        den_own += w * np.float32(t * t)

    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.where(den_shared > 0, num_shared / den_shared, num_own / den_own)
    no_data = (den_shared == 0) & (den_own == 0)
    bright = Z_full[i_short] >= 128  # clipped everywhere: was it blown out or black?
    X[no_data & bright] = I[255] / times.min()
    X[no_data & ~bright] = I[0] / times.max()

    print(f"robertson_radiance: {time.perf_counter() - start:.4f} seconds")
    return X


def tone_map_reinhard(X, key=0.18, white_percentile=99.5, gamma=2.2):
    """
    Simple global tone mapping (Reinhard et al. 2002), on luminance only, keeping each
    pixel's colour ratios. This is NOT the local Durand & Dorsey tone mapper (tone_map in
    Scripts/Debevec.py), so expect a flatter, more "global" look in bright areas.
    Swap that one in for an apples-to-apples comparison with Debevec.
    """
    start = time.perf_counter()
    L = skicol.rgb2gray(X) + 1e-8  # luminance (Rec. 709 weights)
    L_avg = np.exp(np.mean(np.log(L)))  # log-average luminance = the scene's "middle gray"
    Ls = key / L_avg * L
    L_white = np.percentile(Ls, white_percentile)  # this brightness and above maps to white
    Ld = Ls * (1 + Ls / L_white ** 2) / (1 + Ls)
    out = X * (Ld / L)[..., None]
    result = np.clip(out, 0, 1) ** (1 / gamma)
    print(f"tone_map_reinhard: {time.perf_counter() - start:.4f} seconds")
    return result


def produce_robertson_image(aligned_images, exposure_times, n_samples=50_000, seed=0, clip=CLIP):
    """
    Full Robertson pipeline: sample pixels -> response curve -> radiance map -> tone map.

    Params:
        aligned_images: list of the already aligned exposures (uint8 or float in [0, 1])
        exposure_times: exposure time of each image in seconds, in the same order
        n_samples: how many random pixel locations to fit the curve on (plenty, and fast)
        clip: values within clip levels of 0 or 255 get zero weight, None for the paper's weights
    Returns:
        hdr: the radiance map, tone_mapped: the displayable image (float in [0, 1]),
        I: the recovered response curve, history: the change per iteration
    """
    start = time.perf_counter()
    Z_full = to_uint8(aligned_images)
    Z_samples = sample_pixels(Z_full, n_samples, seed)

    weights = robertson_weights(clip)
    I, history = robertson_response(Z_samples, exposure_times, weights=weights)
    hdr = robertson_radiance(Z_full, exposure_times, I, weights=weights)
    tone_mapped = tone_map_reinhard(hdr)

    print(f"\nproduce_robertson_image: {time.perf_counter() - start:.4f} seconds")
    return hdr, tone_mapped, I, history


def synthetic_test(times, gamma=2.2, noise=1.0, n=50_000, seed=0, z_range=(30, 250)):
    """
    Checks the curve on a fake camera whose curve we know, with the paper's weights and with ours.

    The fake camera has a gamma curve that clips at 255, plus a little noise (in pixel values),
    and sees n random radiances spread evenly in log from 0.01 to 50, so with exposures like
    ours a good part of the long exposure is blown out, like our dorm room window.
    We measure the largest relative error of I between pixel values 30 and 249: below 30 the
    true I is so close to 0 that any tiny error is a huge relative error.

    Returns {"paper": error, "ours": error}, e.g. 0.15 means the curve is off by up to 15%.
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=np.float64)
    x = np.exp(rng.uniform(np.log(0.01), np.log(50), n))
    Z = np.stack([
        np.clip(np.round(255 * np.clip(t * x, 0, 1) ** (1 / gamma) + rng.normal(0, noise, n)), 0, 255)
        for t in times
    ]).astype(np.uint8)

    z = np.arange(256)
    true_I = (z / 255) ** gamma
    true_I /= true_I[128]
    lo, hi = z_range

    errors = {}
    for name, clip in (("paper", None), ("ours", CLIP)):
        I, _ = robertson_response(Z, times, weights=robertson_weights(clip))
        errors[name] = float(np.max(np.abs(I[lo:hi] - true_I[lo:hi]) / true_I[lo:hi]))
    return errors

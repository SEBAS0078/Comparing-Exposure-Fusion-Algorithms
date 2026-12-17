import time                    # for profiling functions
import numpy as np             # arrays, and lstsq to solve for the response curve g
from PIL import Image          # opening the photos to read their EXIF metadata
from PIL.ExifTags import Base  # name of the EXIF tag that stores the exposure time
import cv2                     # fast lookups of g (LUT) and math for building/tone mapping the HDR image

def prepare_Z(imgs, channel, N=1024, seed=0):
    """
    prepares/extracts Z,B from the input images to use in debevec.

     Z(i,j) is the pixel values of pixel location number i in image j
        Z: i by j array, where i is the pixel location and j is the number of images/exposures
        so for right now using 3 exposures, Z would be i by 3, where i is the pixel location.

        A key thing here is that Z doesnt have to contain the full image, In their paper they picked the pixels in Z BY HAND.
        With the condition N(P-1) > Zmax - Zmin, where N is the sampled pixel locations and Zmax and Zmin correspond
        to the max and min possible pixel values.

        So for our purposes we'd have 2N > 255. And solving for N gives us 128
        So N > 128. at least, so lets start with that.

        We'll also start with an uniform distribution over the image and see the result.
        If that doesn't work we can try a smarter contrast based approach.

        UPDATE: the uniform grid did NOT work great (see "Problems we ran into" below).
        128 points on a 12x12 grid only just passes N(P-1) > 255, and since the points land wherever the grid
        puts them, some brightness levels barely show up in Z. For those levels the curve is basically just a
        guess from the smoothness term. So now we pick ~N pixels spread across all the brightness levels
        (stratified sampling) instead of spread across the image.

     B(j) is the log delta t, or log shutter speed, for image j
    """
    start = time.perf_counter()

    images = [img[:, :, channel] for img in imgs]

    images = [
        np.clip(
            img * 255 if np.issubdtype(img.dtype, np.floating) and img.max() <= 1
            else img,
            0, 255
        ).astype(np.uint8)
        for img in images
    ]

    # We stratify on the middle exposure (the normal one), since it's the one most likely
    # to have reasonable values everywhere.
    ref = images[len(images) // 2]
    rng = np.random.default_rng(seed)

    # Searching all ~16 million pixels 256 times is slow, so we first grab a big random pool of candidates
    pool = rng.choice(ref.size, size=min(200_000, ref.size), replace=False)
    pool_values = ref.ravel()[pool]

    # Then for every brightness value 0..255 we take a few pixels from the pool that have exactly that value.
    # This way every part of the curve gets actual data, not just the values that happen to be common.
    per_level = int(np.ceil(N / 256))
    chosen = []
    for v in range(256):
        matches = pool[pool_values == v]
        if len(matches) > 0:
            chosen.extend(rng.choice(matches, size=min(per_level, len(matches)), replace=False))

    ys, xs = np.unravel_index(np.array(chosen), ref.shape)

    # Z(i, j): value of sampled pixel i in image j
    Z = np.stack([img[ys, xs] for img in images], axis=1)

    print(f"prepare_Z: {time.perf_counter() - start:.4f} seconds")
    return Z

def to_uint8(img):
    """
    Makes sure an image is uint8 (0-255). Floats in [0, 1] get scaled up.
    If it's already uint8 we return it as is, the old version always clipped and copied it, which
    on our ~16 million pixel photos took almost a second for nothing.
    """
    if img.dtype == np.uint8:
        return img
    if np.issubdtype(img.dtype, np.floating) and img.max() <= 1:
        img = img * 255
    return np.clip(img, 0, 255).astype(np.uint8)


def get_exposure(imgs):
    """
    Extracts exposure information from each picture.
    """
    start = time.perf_counter()

    exposure_times = []

    for path in imgs:
        with Image.open(path) as img:
            exif_data = img.getexif()
            exif_ifd = exif_data.get_ifd(0x8769)
            exposure = exif_ifd.get(Base.ExposureTime)

            if exposure is None:
                raise ValueError(f"Exposure time not found for {path}")

            exposure_times.append(float(exposure))

    print(f"get_exposure: {time.perf_counter() - start:.4f} seconds")
    return np.array(exposure_times)

def Debevec(Z, B, l, w):
    """
    The following algorithm is a direct translation of the Matlab code 
    that Debevec and Malik kindly included at the end of their paper 
    into python/numpy code. 
    
    Estimates the camera response curve g and log radiance values lE from sampled pixels.
    Arguments:
        Z(i,j) is the pixel values of pixel location number i in image j
             Z: i by j array, where i is the pixel location and j is the number of images/exposures
             so for right now using 3 exposures, Z would be i by 3
        B(j) is the log delta t, or log shutter speed, for image j
        l is lamdba, the constant that determines the amount of smoothness
        w(z) is the weighting function value for pixel value z   

    Returns:  
        g(z) is the log exposure corresponding to pixel value z
        lE(i) is the log film irradiance at pixel location 

    Build a system of equations from all the pixel observations, 
    adding constraints to make the response curve smooth and well-defined, 
    then solve for both the camera response curve and the scene radiance.
    
    """
    start = time.perf_counter()
    n = 256 # n count of maximum brightness values (0 + 255 = 256 possible options)

    #This is the system of equations, is a matrix of size: (PN + n + 1) x (N + n) 
    # Where:
    # P = size(Z,1) = number of sampled pixel locations.
    # N = size(Z,2) = number of images.
    A = np.zeros((
        Z.shape[0] * Z.shape[1] + n - 1,
        n + Z.shape[0]
    ))
    
    # One dimensional vector, of size (PN + N) x 1
    #The right-hand-side vector of the linear system (Ax=b)
    b = np.zeros((A.shape[0], 1))

    #1. include teh data fitting equations
    k = 0

    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            wij = w[Z[i, j]]

            A[k, Z[i, j]] = wij
            A[k, n + i] = -wij
            b[k, 0] = wij * B[j]

            k += 1

    #2. Fix the curve by setting its middle value to 0
    A[k, n//2] = 1
    k += 1

    #3. Include the smoothness equation:
    #This encourages the estimated response curve to be smooth. Neighboring values shouldn't change too abruptly.
    # Mathematically, we're approximating the second derivative:
    for i in range(n - 2):
        A[k, i] = l * w[i + 1]
        A[k, i + 1] = -2 * l * w[i + 1]
        A[k, i + 2] = l * w[i + 1]

        k += 1

    #4. Solve the system by finding the least-squares solution.
    x = np.linalg.lstsq(A, b, rcond=None)[0]

    response_curve = x[:n].flatten() #response curve.

    end = time.perf_counter()
    print(f"Debevec: {end - start:.4f} seconds")

    return response_curve

def compute_hdr(aligned_images, exposure_times, response_curves, w):
    """
    Uses the estimated response curves and exposure times to reconstruct the HDR radiance map from the full set of aligned images.
    Reconstructs radiance for every pixel using g, the aligned images, and exposure times.

    This used to run one channel at a time, but now it does all three channels together, because the
    weights are shared between channels (see problem 5 below).
        response_curves: list with the g curve for each channel [g_R, g_G, g_B]
    Returns the radiance map, and a mask of the pixels that had no trustworthy exposure (guesses).
    """
    start = time.perf_counter()

    # Z[j]: exposure j as uint8, shape (H, W, 3)
    Z = [to_uint8(img) for img in aligned_images]

    B = np.log(exposure_times).astype(np.float32)

    # Shared weights: in the paper (Eq. 6) every channel gets its own weight w(Z), so at the same pixel
    # red could mostly come from one exposure and blue from another. That's fine when the exposures agree,
    # but at sharp edges (like the window bars) ours don't, so the channels ended up describing different
    # things and we got magenta/cyan/green speckles.
    # Now an exposure is only as trustworthy as its WORST channel at that pixel, and all three channels
    # use that same weight, so every channel of a pixel comes from the same mix of exposures.
    # Speed: w[Z[..., c]] (numpy fancy indexing on one channel at a time) was most of this function's time.
    # cv2.LUT does the same lookup on all three channels at once and is a lot faster, and np.minimum on
    # the three channels is about 4x faster than .min(axis=-1) (reducing over an axis of only 3 values is slow).
    # JPEGs don't clip cleanly at exactly 0 or 255: compression scatters blown out areas across values
    # like 250-254 (and black areas across 1-5). The hat function gives 254 a weight of 1 instead of 0,
    # so when every other exposure is clipped, that one "almost clipped" reading ends up deciding the
    # whole pixel. So for building the radiance map, we treat anything within 5 levels of the ends
    # as clipped too. (We keep the normal hat function for solving the curve itself.)
    w = w.astype(np.float32).copy()
    w[:6] = 0
    w[250:] = 0

    pixel_weights = []
    for img in Z:
        channel_weights = cv2.LUT(img, w)
        pixel_weights.append(np.minimum(np.minimum(channel_weights[..., 0], channel_weights[..., 1]), channel_weights[..., 2]))

    denominator = sum(pixel_weights)

    # denominator == 0 means that in EVERY exposure at least one channel is 0 or 255, so we have no
    # exposure we fully trust for this pixel.
    #
    # We used to patch these with fill_invalid_pixels (copy the nearest valid pixel), and that's
    # what gave us the green sky: the blue channel of the sky is 255 even in the short exposure,
    # so the sky's blue radiance was getting copied from the dark window frame right next to it.
    #
    # Instead: if the pixel is bright, we read it from the shortest exposure (the one least blown out).
    # Any channel that's still 255 there just becomes g(255), i.e. "AT LEAST this bright".
    # Same idea flipped for dark pixels, we read them from the longest exposure.
    # Since all three channels come from the same exposure, the color stays consistent.
    invalid = denominator == 0
    shortest = np.argmin(exposure_times)
    longest = np.argmax(exposure_times)

    brightest_channel = np.maximum(np.maximum(Z[shortest][..., 0], Z[shortest][..., 1]), Z[shortest][..., 2])
    too_bright = invalid & (brightest_channel >= 128)
    too_dark = invalid & ~too_bright

    # One lookup table per channel, stacked so cv2.LUT can look up all 3 channels in one go
    g = np.stack([np.asarray(curve, dtype=np.float32) for curve in response_curves], axis=-1)[None]  # (1, 256, 3)

    # Weighted average of g(Z) - ln(dt) over the exposures, all three channels at once.
    # We add one exposure at a time instead of stacking them all, since these arrays are huge.
    numerator = np.zeros(Z[0].shape, dtype=np.float32)
    for j, img in enumerate(Z):
        log_exposure = cv2.LUT(img, g) - B[j]     # g(Z_ij) - ln(dt_j)
        numerator += pixel_weights[j][..., None] * log_exposure
        if j == shortest:
            log_hdr_shortest = log_exposure
        if j == longest:
            log_hdr_longest = log_exposure

    log_hdr = np.divide(
        numerator,
        denominator[..., None],
        out=np.zeros_like(numerator),
        where=denominator[..., None] > 0
    )

    log_hdr[too_bright] = log_hdr_shortest[too_bright]
    log_hdr[too_dark] = log_hdr_longest[too_dark]

    hdr = cv2.exp(log_hdr)

    print(f"compute_hdr: {time.perf_counter() - start:.4f} seconds")

    # We also return which pixels had no trustworthy exposure (their values are "at least / at most"
    # guesses), so tone_map can treat their color more carefully (see problem 7)
    return hdr, invalid

def tone_map_global(hdr, key=0.18, gamma=2.2, contrast=1.2, black_percentile=0.5):
    """
    Reinhard's global tone mapping operator, applied to luminance only, plus a black point and an S-curve.

    NOTE: this was our tone_map until problem 7 (see below). It's global, so everything that's equally bright
    gets the same treatment wherever it is, which turned bright windows into a white glow. We now use the
    local tone_map below, but we keep this one around to compare.

    Our first version scaled by the 99th percentile and then did L / (1 + L) on each channel
    separately. Two problems with that:
        - the 99th percentile is decided by the super bright window, so everything else
          ends up squished into the dark end -> dark image.
        - compressing R, G and B separately changes the ratios between them, and those
          ratios ARE the color -> washed out colors.

    Then plain Reinhard still looked washed out (see problem 6): it never outputs a real black
    and barely reaches white, so the whole image lives in a squished middle range.

    So now we:
        1. compute the luminance (how bright each pixel is, ignoring color)
        2. scale it so the log-average luminance of the scene lands on a "middle gray" (key = 0.18)
        3. compress only the luminance with Reinhard's curve
        4. set a black point, so the darkest pixels actually go to black
        5. add contrast with an S-curve (contrast = 1 is gentle, 1.4 is punchy)
        6. put the color back by keeping each pixel's original R:G:B ratios
    """
    start = time.perf_counter()

    # 1. luminance (standard Rec. 709 weights, green counts the most because our eyes are most sensitive to it)
    Lw = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2]

    # 2. log-average luminance = the overall "key" of the scene. Using the log average means a small
    # super bright window can't drag the whole exposure around like the percentile did.
    L_avg = np.exp(np.mean(np.log(Lw + 1e-6)))
    L = key * Lw / L_avg

    # 3. Reinhard's operator. L_white is the luminance that gets mapped to pure white,
    # everything brighter than that just clips.
    L_white = np.percentile(L, 99.5)
    Ld = L * (1 + L / L_white**2) / (1 + L)

    # 4. black point: Reinhard never gets to 0, our darkest 1% of pixels were sitting at ~0.09 instead
    # of ~0.02 like the camera's own JPEG. So we stretch things so the darkest 0.5% become black.
    black = np.percentile(Ld, black_percentile)
    Ld = np.clip((Ld - black) / (1 - black), 0, None)

    # 5. S-curve: a sigmoid centered on the median brightness. Darks get a bit darker and brights a bit
    # brighter, which is pretty much what the camera does to its own JPEGs. We do it on the gamma
    # encoded values (what we actually see), then go back to linear.
    L_display = np.clip(Ld, 0, 1) ** (1 / gamma)
    mid = np.median(L_display)
    sigmoid = lambda x: 1 / (1 + np.exp(-contrast * 4 * (x - mid)))
    L_display = (sigmoid(L_display) - sigmoid(0)) / (sigmoid(1) - sigmoid(0))   # keep 0 -> 0 and 1 -> 1
    Ld = L_display ** gamma

    # 6. keep the color ratios, only change the brightness
    rgb = hdr / (Lw[..., None] + 1e-9) * Ld[..., None]

    result = (np.clip(rgb, 0, 1) ** (1 / gamma) * 255).astype(np.uint8)

    print(f"tone_map_global: {time.perf_counter() - start:.4f} seconds")
    return result


def tone_map(hdr, guessed=None, mid_gray=0.42, white=0.9, contrast=1.2, black_percentile=0.5, gamma=2.2,
             sigma_space=0.02, sigma_range=0.4):
    """
    Local tone mapping, based on Durand & Dorsey 2002 ("Fast Bilateral Filtering for the Display of
    High-Dynamic-Range Images"), plus the black point and S-curve from our global version.

    The idea: split the (log) brightness into two layers
        - base:   the big, smooth brightness differences ("the window is way brighter than the room")
        - detail: the small stuff on top (the trees, the blinds, the texture of the wall)
    and only compress the base. That way the window gets pulled down to fit on the screen, but the
    trees inside it keep their contrast, instead of everything bright getting squished to white.

    All the parameters are relative to the image itself (medians, percentiles, image size), so the
    same defaults should work for any set of photos (see problem 7 below).
        guessed:   boolean mask of pixels that had no trustworthy exposure (from compute_hdr), their
                   color is a guess so we don't push it, we fade it toward white instead
        mid_gray:  where the median brightness ends up on screen (0.42 = about 107 out of 255)
        white:     where the brightest areas (the window) end up on screen, a bit below 1 so there's
                   still room for the detail and the color inside them
        contrast:  strength of the final S-curve
    """
    start = time.perf_counter()

    # 1. luminance, in log10 (Durand works in the log domain since that's closer to how we see brightness)
    Lw = 0.2126 * hdr[..., 0] + 0.7152 * hdr[..., 1] + 0.0722 * hdr[..., 2] + 1e-9
    log_L = np.log10(Lw).astype(np.float32)

    # 2. split into base + detail with a bilateral filter. A bilateral filter blurs, but it doesn't blur
    # across strong edges (like the window frame), so the base keeps the window and the room separate.
    # Running it at full resolution with such a big neighborhood takes forever, so (like Durand & Dorsey
    # suggest) we compute the base on a small copy and scale it back up. The base is smooth anyway.
    height, width = log_L.shape
    scale = min(1.0, 1000 / max(height, width))
    small = cv2.resize(log_L, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sigma_pixels = sigma_space * max(small.shape)
    base_small = cv2.bilateralFilter(small, int(2 * round(sigma_pixels) + 1), sigma_range, sigma_pixels)
    base = cv2.resize(base_small, (width, height), interpolation=cv2.INTER_LINEAR)
    detail = log_L - base

    # 3. compress the base just enough. We want two things:
    #       the median of the base  -> mid_gray on screen   (so the room is nicely exposed)
    #       the brightest base area -> white on screen      (so the window fits, with a bit of room left)
    # That's two equations (scale k and offset) for a straight line in log space. If the scene already
    # fits, k would be > 1 (stretching), so we cap it at 1 and only move the exposure.
    # (Our first version pinned the brightest area to exactly 1 and then brightened everything on top,
    # so the window still ended up glowing white.)
    base_mid = np.median(base)
    base_high = np.percentile(base, 99)
    target_mid = np.log10(mid_gray ** gamma)       # targets in linear log10
    target_white = np.log10(white ** gamma)
    k = min(1.0, (target_white - target_mid) / max(base_high - base_mid, 1e-6))
    offset = target_mid - k * base_mid
    # Speed: k and offset are float64 numbers, and multiplying our float32 image by a float64 number
    # quietly turned everything after this point into float64 (twice the memory, a lot slower).
    # So we convert them to float32 first. Same for every number we use on the full image below.
    k, offset = np.float32(k), np.float32(offset)
    Ld = cv2.exp((k * base + offset + detail) * np.float32(np.log(10)))   # 10 ** x, with cv2's faster exp

    # 4. go to display values (gamma) and set the black point, so the darkest pixels actually go to black
    Ld = cv2.pow(Ld, 1 / gamma)
    black = np.float32(np.percentile(Ld, black_percentile))
    Ld = np.clip((Ld - black) / (1 - black), 0, None)

    # 5. S-curve around the median for a bit of extra punch (same as in tone_map_global)
    mid = np.float32(np.median(Ld))
    steepness = np.float32(contrast * 4)
    sigmoid = lambda x: 1 / (1 + np.exp(-steepness * (x - mid)))
    Ld = (sigmoid(Ld) - sigmoid(0)) / (sigmoid(1) - sigmoid(0))   # keep 0 -> 0 and 1 -> 1

    # 6. back to linear, and put the color back by keeping each pixel's R:G:B ratios
    Ld = cv2.pow(np.clip(Ld, 0, None), gamma)
    rgb = hdr * (Ld / Lw)[..., None]

    # 7. colors that don't fit on screen (some channel above 1).
    # Just clipping each channel at 1 shifts the color: on the window, green and blue clipped while red
    # didn't, so it turned mint/cyan. What we do instead depends on whether we measured the color or guessed it:
    #   - measured: scale the whole pixel down so its brightest channel is exactly 1, which keeps the real color
    #   - guessed (no trustworthy exposure, like the dorm sky): keeping the exact color would just exaggerate
    #     our guess (that's what made the dorm sky deep blue), so we fade it toward white instead
    #
    # Speed: this used to compute both versions for every pixel of the image and then pick one with np.where,
    # which was the slowest part of the whole Debevec pipeline (around 10 seconds). Only the pixels that
    # actually overflow need fixing, and that's a small part of the image (mostly the window), so now
    # we only do the math on those pixels.
    overflow = np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    if guessed is None:
        guessed = np.zeros(Lw.shape, dtype=bool)

    fix = overflow > 1
    measured = fix & ~guessed
    rgb[measured] /= overflow[measured][:, None]

    fix_guessed = fix & guessed
    pixels = rgb[fix_guessed]
    pixel_overflow = overflow[fix_guessed][:, None]
    gray = np.minimum(Ld[fix_guessed][:, None], 1.0)
    fade = np.clip((1 - gray) / np.maximum(pixel_overflow - gray, 1e-9), 0, 1)
    rgb[fix_guessed] = gray + (pixels - gray) * fade

    result = (cv2.pow(np.clip(rgb, 0, 1), 1 / gamma) * 255).astype(np.uint8)

    print(f"tone_map: {time.perf_counter() - start:.4f} seconds")
    return result


def log_radiance_map(hdr):
    """
    The way the paper shows its radiance maps: no tone mapping, just the log of the radiance,
    stretched linearly so the darkest value is black and the brightest is white.

    All three channels share the same min and max, so the ratios between R, G and B (the color)
    are kept. Taking the log squeezes our ~3,800:1 range into something a screen can show, but
    without any of the local contrast tricks of tone_map, so it's a fair "paper" baseline to compare against.

    Returns a float image in [0, 1].
    """
    log_hdr = np.log(np.maximum(hdr, 1e-12))   # hdr is exp(...) so it's positive, the max is just a safety net
    lo, hi = log_hdr.min(), log_hdr.max()
    return (log_hdr - lo) / (hi - lo)


def weighting_function():
    """
    Tells the HDR algorithm how much to trust each pixel intensity value when estimating radiance.
    """
    start = time.perf_counter()

    z = np.arange(256)
    weights = np.minimum(z, 255 - z)

    print(f"weighting_function: {time.perf_counter() - start:.4f} seconds")
    return weights

def produce_final_image(aligned_images, image_paths, l = 100):
    """
    Params:
        aligned_images: list of the already aligned exposures to merge (uint8)
        image_paths: paths of the original photos, in the same order as aligned_images.
            Only used to read each exposure time from the EXIF metadata (the aligned arrays don't carry it).
        l is lamdba, the constant that determines the amount of smoothness for the Debevec algorithm
            (we started with 10, but that let the curve wiggle around too much, 100 gives a much cleaner curve)
        w(z) is the weighting function value for pixel value z  for the Debevec algorithm
    """
    start = time.perf_counter()
    steps = {}  # seconds spent in each step, for the breakdown at the end

    exposure_times = timed(steps, "get_exposure", get_exposure, image_paths)
    w = timed(steps, "weighting_function", weighting_function)

    # One response curve shared by all three channels (see problem 8 below).
    # The paper (Section 2.6) solves a separate curve per channel, and that's what we did at first. But each
    # channel's curve can drift on its own wherever the data is thin (usually the bright end), and then
    # a neutral gray comes out tinted: the red curve flattening gave us blue highlights (problem 4), and with
    # a badly spaced set of exposures the green curve drifted and turned the window lime green.
    # Camera JPEGs are already white balanced, so the camera uses (basically) the same curve for R, G and B.
    # So we pool the samples from all three channels and solve ONE curve with 3x the data.
    print("\nSolving one response curve for all channels...")
    Z = np.concatenate(
        [timed(steps, "prepare_Z", prepare_Z, aligned_images, channel, N=512) for channel in range(3)],
        axis=0
    )

    response_curve = timed(steps, "Debevec", Debevec,
        Z,
        np.log(exposure_times),
        l,
        w
    )

    response_curves = [response_curve] * 3

    # But the radiance map is built with all three channels at once, since they share weights (see problem 5)
    hdr_rgb, guessed = timed(steps, "compute_hdr", compute_hdr,
        aligned_images,
        exposure_times,
        response_curves,
        w
    )

    # Fix for white highlights turning blue (see problem 4 below).
    # If a pixel is (basically) 255 in ALL three channels even in the shortest exposure, it's a pure white highlight,
    # just too bright to measure. But each channel has its own response curve, and they don't agree at the
    # very top (red flattens out, so g_red(255) ends up way lower than g_blue(255)). So those pixels came
    # out blue instead of white. We know they're white, so we give them the same value in every channel,
    # the brightest of the three estimates (again: "at least this bright").
    shortest = np.argmin(exposure_times)
    shortest_img = aligned_images[shortest]
    if np.issubdtype(shortest_img.dtype, np.floating) and shortest_img.max() <= 1:
        shortest_img = shortest_img * 255

    # same "almost clipped counts as clipped" margin as in compute_hdr
    fully_clipped = np.all(shortest_img >= 250, axis=-1)
    hdr_rgb[fully_clipped] = hdr_rgb[fully_clipped].max(axis=-1, keepdims=True)

    # Tone map the RGB image
    toned_mapped = timed(steps, "tone_map", tone_map, hdr_rgb, guessed=guessed)

    print_breakdown("produce_final_image", steps, time.perf_counter() - start)

    return hdr_rgb, toned_mapped


def timed(steps, name, fn, *args, **kwargs):
    """
    Calls fn(*args, **kwargs) and adds the seconds it took to steps[name].
    Adds instead of overwriting, so a step that runs once per channel/exposure gets its total.
    """
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    steps[name] = steps.get(name, 0) + time.perf_counter() - start
    return result


def print_breakdown(pipeline, steps, total):
    """
    Prints what percentage of the total time each step took.
    Whatever isn't inside a timed step (small fixes, conversions) shows up as "other".
    """
    steps = dict(steps)
    steps["other"] = total - sum(steps.values())
    print(f"\n{pipeline}: {total:.4f} seconds")
    for name, seconds in sorted(steps.items(), key=lambda s: s[1], reverse=True):
        print(f"  {name}: {100 * seconds / total:.1f}%")
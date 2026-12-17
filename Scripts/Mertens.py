import time                      # for profiling functions
import sys                       # sys.float_info: tiny number so we never divide by zero when normalizing weights
import numpy as np               # arrays and the per-pixel weight math
import cv2                       # Laplacian for contrast, pyrDown/pyrUp for the pyramids
import matplotlib.pyplot as plt  # showing the weight maps


def to_float32(images):
    """
    Converts uint8 images (0-255) to float32 in [0, 1], and float images to float32 as they are.
    We use float32 instead of img_as_float's float64 to halve the memory every step has to go through.
    """
    images = np.asarray(images)
    if images.dtype == np.uint8:
        return images.astype(np.float32) / 255
    return images.astype(np.float32)


def power(measure, exponent):
    """
    measure ** exponent, but skips the work when the exponent is 1 (the default),
    and keeps the result float32 (a numpy integer exponent would quietly turn it back into float64).
    """
    if exponent == 1:
        return measure
    return measure ** np.float32(exponent)


def build_W(aligned_images, w = [1,1,1]):
    """
    Computes the normalized weight maps, how much each exposure should count at each pixel.

    For every pixel of every exposure we score Contrast C, Saturation S and Well-exposedness E,
    combine them as W = C^wC * S^wS * E^wE, and normalize so the N weights at each pixel sum to 1.

    Params:
        aligned_images: the N aligned exposures (uint8 or float)
        w: the exponents [wC, wS, wE]. An exponent of 0 turns that measure off.
    Returns:
        W_normalized: (N, H, W) array, W_normalized[k] is the weight map of exposure k
    """
    start = time.perf_counter()
    w = np.abs(w)
    images = np.asarray(aligned_images)
    images_float = to_float32(images)
    R, G, B = images_float[..., 0], images_float[..., 1], images_float[..., 2]

    # Everything is float32 instead of float64: half the memory to move around, and
    # more than enough precision for weights. That alone made every step here faster.

    # If a measure is turned off (exponent 0) we just don't multiply it in,
    # same as before when we left it at zeros and relied on 0**0 = 1.
    W = np.ones(images.shape[:3], dtype=np.float32)

    #Compute C, Contrast: absolute value of the Laplacian of the grayscale image.
    # Same weights as skimage's rgb2gray, and cv2.Laplacian with ksize=1 is the same
    # 4-neighbour filter as scipy's laplace (BORDER_REFLECT matches scipy's 'reflect' mode), just faster.
    if w[0]:
        gray = 0.2125 * R + 0.7154 * G + 0.0721 * B
        C = np.stack([np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)) for g in gray])
        # In perfectly flat areas the Laplacian should be exactly 0, but rounding leaves tiny leftovers
        # (around 1e-16 in float64, 1e-8 in float32). Normalizing only looks at ratios, so whichever exposure
        # happened to get the bigger leftover took all the weight. A real edge between two 8-bit values
        # is way bigger than 1e-6, so anything below that is rounding and we set it to 0.
        C[C < 1e-6] = 0
        W *= power(C, w[0])

    #Compute S, Saturation: std across R, G and B.
    # np.std over an axis of only 3 values is slow, so we write out the formula ourselves.
    if w[1]:
        if images.dtype == np.uint8:
            # With integers the std is exact: var = mean(x^2) - mean(x)^2, which for 3 values is
            # (3*(r^2 + g^2 + b^2) - (r + g + b)^2) / 9. This matters on gray pixels, where float32
            # gives a tiny 1e-8 instead of exactly 0 and that random leftover would decide the weights.
            r, g, b = (images[..., c].astype(np.int32) for c in range(3))
            total = r + g + b
            S = np.sqrt((3 * (r * r + g * g + b * b) - total * total).astype(np.float32)) / (3 * 255)
        else:
            mean = (R + G + B) / 3
            S = np.sqrt(((R - mean) ** 2 + (G - mean) ** 2 + (B - mean) ** 2) / 3)
        W *= power(S, w[1])

    #Compute E, well-exposedness: gaussian around 0.5 per channel, multiplied across channels
    sigma = 0.2 #sigma set to 0.2. Don't ask why, directly from Mertens
    if w[2]:
        if images.dtype == np.uint8:
            # A uint8 channel can only be one of 256 values, so instead of calling np.exp on
            # every pixel we compute the curve once for 0..255 and look the values up.
            # Same trick that makes Debevec's compute_hdr fast with g[Z].
            lut = np.exp(-((np.arange(256) / 255 - 0.5) ** 2) / (2 * sigma ** 2)).astype(np.float32)
            E = lut[images[..., 0]] * lut[images[..., 1]] * lut[images[..., 2]]
        else:
            E = np.prod(np.exp(-((images_float - 0.5) ** 2) / (2 * sigma ** 2)), axis=-1)
        W *= power(E, w[2])

    epsilon = sys.float_info.epsilon
    W += epsilon # to prevent 0 division

    #Normalize so the weights at each pixel sum to 1 across exposures (axis 0)
    W_normalized = W / np.sum(W, axis=0, keepdims=True)

    # #Check:
    # print(np.allclose(W_normalized.sum(axis=0), 1))
    # print(np.isnan(W_normalized).any())

    print(f"build_W: {time.perf_counter() - start:.4f} seconds")
    return W_normalized


def display_weights(W_normalized, titles = ["Weights: Long", "Weights: Normal", "Weights: Short"]):
    """
    Shows the normalized weight map of each exposure on the same 0-1 scale.
    White = this exposure supplies almost all of the pixel, black = it contributes almost nothing.
    """
    fig, axes = plt.subplots(1, len(W_normalized), figsize=(18, 6))
    for ax, weights, title in zip(axes, W_normalized, titles):
        im = ax.imshow(weights, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.colorbar(im, ax=axes, fraction=0.015)
    plt.show()


def blend_naive(aligned_images_float, W_normalized):
    """
    The "naive" fusion straight from the paper's equation: R = sum_k W_k * I_k, pixel by pixel.

    It works, but the weights jump between exposures from one pixel to the next,
    so it gives salt and pepper noise and seams. We keep it as the "before" image.
    """
    start = time.perf_counter()

    #Stack Images
    stacked = np.stack(aligned_images_float, axis=0)

    #Make the weights broadcast so that each weight then multiplies all three colour channels of its pixel.
    W_normalized_b = W_normalized[..., np.newaxis]

    #Multiply, then sum over the exposure axis.
    final_image_naive = np.clip((stacked * W_normalized_b).sum(axis=0), a_min = 0, a_max =1)

    print(f"blend_naive: {time.perf_counter() - start:.4f} seconds")
    return final_image_naive


def number_of_layers(image_shape, t = 16):
    """
    How many times to halve the image so the coarsest pyramid level is about t pixels across
    (on its short side). Every pyramid (images and weights) has to use the same number so their levels line up.

    Params:
        image_shape: (H, W) of one image
        t: rough size in pixels of the coarsest level
    Returns:
        the number of halvings (the pyramid has layers + 1 levels)
    """
    return int(np.log2(min(image_shape[:2]) / t)) + 1


def gaussian_pyramid(image, layers):
    """
    Blurred, downsampled copies of the image: G[0] is the image itself, each next level is half the size.

    We used skimage's pyramid_gaussian at first, but it was the slowest part of the whole pipeline.
    cv2.pyrDown does exactly the Burt & Adelson step: blur with the small [1 4 6 4 1]/16 kernel,
    then drop every other row and column. It's much faster because it's a fixed 5 tap filter
    instead of a general purpose blur and resampling.
    """
    G = [image]
    for _ in range(layers):
        G.append(cv2.pyrDown(G[-1]))
    return G


def upsample(image, shape):
    """
    Enlarges a pyramid level to the size of the level above it, the opposite of pyrDown.

    This used to be skimage's resize, which took over 2 seconds for a single full size image,
    because it's a general interpolation that works on all 3 axes (even the colour one) in float64.
    cv2.pyrUp inserts zeros between pixels and blurs with the same kernel as pyrDown.
    We pass the exact size because odd dimensions don't double back evenly (e.g. 3456 -> 1728 -> 864 is fine, 5 -> 3 -> 6 isn't).
    """
    return cv2.pyrUp(image, dstsize=(shape[1], shape[0]))


def laplacian_pyramid(aligned_image_float, layers):
    """
    1. Split: Computes the Laplacian Pyramid for a given image, given a number of layers(splits).

    Every level is the detail lost between a gaussian level and the next (smaller) one:
    L[l] = G[l] - upsample(G[l+1]). The last level is the coarsest gaussian level itself
    (the tiny blurry photo), which we need to rebuild the image.
    Needs float32 input so the differences can go negative.
    """
    G = gaussian_pyramid(aligned_image_float, layers)

    L = []
    for i, img in enumerate(G):
        #upsample l+1
        if i < len(G) - 1 :
            L.append(img - upsample(G[i + 1], img.shape))
        else:
            L.append(img)
    return L


def weight_pyramids(W_normalized, layers):
    """
    2. Decompose each normalized weight map into a Gaussian pyramid (blurred, downsampled weights).

    At the coarse levels the weights are heavily blurred, which gets rid of the pixel to pixel
    flickering that caused the noise in the naive blend. Blurring is linear, so the weights
    still sum to 1 at every level.

    Returns:
        Gw: Gw[k][l] is the weights of exposure k at level l, shape (h, w)
    """
    start = time.perf_counter()
    w_p = [gaussian_pyramid(weights, layers) for weights in W_normalized]
    
    print(f"weight_pyramids: {time.perf_counter() - start:.4f} seconds")
    return w_p


def blend_pyramids(L, Gw):
    """
    3. At every level, blend the Laplacian layers with the Gaussian weights.
    That's the same weighted sum as the naive blend, once per level.

    Params:
        L: L[k][l] Laplacian level l of exposure k, shape (h, w, 3)
        Gw: Gw[k][l] weights of exposure k at level l, shape (h, w)
    Returns:
        one blended Laplacian pyramid
    """
    start = time.perf_counter()
    blended = []
    for level in range(len(L[0])):
        blended.append(sum(Gw[exposure][level][..., np.newaxis] * L[exposure][level] for exposure in range(len(Gw))))
    print(f"blend_pyramids: {time.perf_counter() - start:.4f} seconds")
    return blended


def collapse(pyramid):
    """
    4. Collapse a Laplacian pyramid back into one image.

    Start at the coarsest level and work up: enlarge what we have to the next level's size
    and add that level's detail. Clipped to [0, 1] since blending detail layers can overshoot a bit at edges.
    """
    start = time.perf_counter()
    R = pyramid[-1]

    for img in pyramid[-2::-1]:
        R = img + upsample(R, img.shape)

    R = np.clip(R, a_max=1, a_min=0)
    print(f"collapse: {time.perf_counter() - start:.4f} seconds")
    return R


def fuse_exposures(aligned_images, w = [1,1,1], t = 16):
    """
    Full Mertens exposure fusion pipeline: weights -> pyramids -> blend per level -> collapse.

    Params:
        aligned_images: list of the already aligned exposures to fuse (uint8 or float)
        w: exponents [wC, wS, wE] for Contrast, Saturation and Well-exposedness
        t: rough size in pixels of the coarsest pyramid level
    Returns:
        fused: the fused image, float in [0, 1]
        W_normalized: the weight maps, so we can display them or reuse them for the naive blend
    """
    start = time.perf_counter()
    steps = {}  # seconds spent in each step, for the breakdown at the end

    aligned_images_float = to_float32(aligned_images)

    W_normalized = timed(steps, "build_W", build_W, aligned_images, w)

    layers = timed(steps, "number_of_layers", number_of_layers, aligned_images_float[0].shape, t)

    L = [timed(steps, "laplacian_pyramid", laplacian_pyramid, img, layers) for img in aligned_images_float]
    print(f"laplacian_pyramid: {steps['laplacian_pyramid']:.4f} seconds")

    Gw = timed(steps, "weight_pyramids", weight_pyramids, W_normalized, layers)

    blended = timed(steps, "blend_pyramids", blend_pyramids, L, Gw)

    fused = timed(steps, "collapse", collapse, blended)

    print_breakdown("fuse_exposures", steps, time.perf_counter() - start)
    return fused, W_normalized


def timed(steps, name, fn, *args, **kwargs):
    """
    Calls fn(*args, **kwargs) and adds the seconds it took to steps[name].
    Adds instead of overwriting, so a step that runs once per exposure gets its total.
    """
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    steps[name] = steps.get(name, 0) + time.perf_counter() - start
    return result


def print_breakdown(pipeline, steps, total):
    """
    Prints what percentage of the total time each step took.
    Whatever isn't inside a timed step (like converting to float) shows up as "other".
    """
    steps = dict(steps)
    steps["other"] = total - sum(steps.values())
    print(f"\n{pipeline}: {total:.4f} seconds")
    for name, seconds in sorted(steps.items(), key=lambda s: s[1], reverse=True):
        print(f"  {name}: {100 * seconds / total:.1f}%")

import matplotlib.pyplot as plt          # showing the images and the alignment overlay
import skimage.color as skicol           # rgb2gray: alignment is estimated on grayscale images
import numpy as np                       # arrays, masks and cropping to the shared region
from skimage.transform import rescale    # downscaling images to estimate alignment faster
import cv2                               # findTransformECC finds the shift/rotation, warpAffine applies it
import time                              # for profiling functions

def display_images(images, titles, cmap=None, figsize=None):
    """
    Displays multiple images side by side.

    Args:
        images: List of images/2D arrays.
        titles: List of titles, one per image.
        cmap: Optional colormap, e.g. 'gray'.
        figsize: Optional figure size (width, height).
    """
    if len(images) != len(titles):
        raise ValueError("There must be one title per image.")

    n = len(images)
    figsize = figsize or (5 * n, 5)

    fig, axes = plt.subplots(1, n, figsize=figsize)

    # Handle the single-image case
    if n == 1:
        axes = [axes]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    
def initial_homography(ref_small, mov_small, n_features=5000):
    """
    Rough first guess of the motion between two exposures, for handheld shots.

    ECC only refines a guess: starting from "no motion" it can find shifts of a few pixels, but not the
    hundreds of pixels (plus zoom/tilt) a handheld camera can move. So we first match feature points
    (ORB corners) between the two images and fit a homography to them with RANSAC, which ignores the
    matches that don't agree with the rest (wrong matches, or things that moved in the scene).

    The exposures look very different, so we equalize each histogram first: that makes a dark and a
    bright version of the same corner look similar enough for ORB to match them.

    Returns a 3x3 homography that maps reference coordinates -> moving image coordinates, which is the
    same direction ECC uses (we warp with WARP_INVERSE_MAP).
    """
    def prepare(gray):
        return cv2.equalizeHist((np.clip(gray, 0, 1) * 255).astype(np.uint8))

    orb = cv2.ORB_create(n_features)
    kp_ref, des_ref = orb.detectAndCompute(prepare(ref_small), None)
    kp_mov, des_mov = orb.detectAndCompute(prepare(mov_small), None)
    if des_ref is None or des_mov is None:
        raise RuntimeError("Handheld alignment failed: no feature points found.")

    # crossCheck keeps a match only if each point is the other's best match, cheap way to drop bad ones
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des_ref, des_mov)
    if len(matches) < 10:
        raise RuntimeError(f"Handheld alignment failed: only {len(matches)} feature matches.")

    ref_pts = np.float32([kp_ref[m.queryIdx].pt for m in matches])
    mov_pts = np.float32([kp_mov[m.trainIdx].pt for m in matches])

    H, inliers = cv2.findHomography(ref_pts, mov_pts, cv2.RANSAC, 3.0)
    if H is None:
        raise RuntimeError("Handheld alignment failed: could not fit a homography.")

    return H.astype(np.float32), int(inliers.sum()), len(matches)


def align_image(reference, image_to_align, scale=0.25,
                max_iterations=500, epsilon=1e-6, display=False, handheld=False):
    """
    Aligns image_to_align to reference. Returns the aligned image (same size as reference) and a mask
    of the pixels that are actually covered by image_to_align.

    handheld=False (tripod): ECC with a Euclidean motion (shift + rotation), starting from "no motion".
        Fewer parameters, so it's the most stable choice when the camera barely moved.
    handheld=True: a rough homography from feature matches (initial_homography), refined with ECC.
        A homography also handles zoom and perspective (tilting the camera), large shifts, and images
        of different sizes (e.g. cropped differently).
    """
    # Convert images to grayscale
    ref_gray = (
        skicol.rgb2gray(reference)
        if reference.ndim == 3 else reference
    )

    mov_gray = (
        skicol.rgb2gray(image_to_align)
        if image_to_align.ndim == 3 else image_to_align
    )

    # Resize for faster alignment estimation
    ref_small = rescale(
        ref_gray, scale, anti_aliasing=True
    ).astype(np.float32)

    mov_small = rescale(
        mov_gray, scale, anti_aliasing=True
    ).astype(np.float32)

    # Starting guess for ECC
    if handheld:
        motion = cv2.MOTION_HOMOGRAPHY
        warp_matrix, n_inliers, n_matches = initial_homography(ref_small, mov_small)
        if display:
            print(f"Feature matches: {n_matches}, consistent with the homography: {n_inliers}")
    else:
        motion = cv2.MOTION_EUCLIDEAN
        warp_matrix = np.eye(2, 3, dtype=np.float32)

    # ECC termination criteria
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        max_iterations,
        epsilon
    )

    # Refine the guess with ECC
    try:
        correlation, warp_matrix = cv2.findTransformECC(
            ref_small,
            mov_small,
            warp_matrix,
            motion,
            criteria
        )
    except cv2.error as e:
        if not handheld:
            raise RuntimeError("Image alignment failed.") from e
        # The feature match is usually already within a pixel or two, so we can still use it
        print("ECC did not converge, using the feature-based homography as is.")

    # Convert the motion found on the small images to full resolution.
    # The small images are full * s, so: full_ref -> small_ref (S_ref), apply the warp, small_mov -> full_mov (S_mov^-1).
    # For a shift + rotation this only rescales the translation (what we used to do by hand),
    # but for a homography the perspective terms change too, so we do the general version for both.
    small_h, small_w = ref_small.shape
    full_h, full_w = reference.shape[:2]
    S_ref = np.diag([small_w / full_w, small_h / full_h, 1.0])
    S_mov = np.diag([mov_small.shape[1] / image_to_align.shape[1], mov_small.shape[0] / image_to_align.shape[0], 1.0])

    warp_3x3 = np.vstack([warp_matrix, [0, 0, 1]]) if warp_matrix.shape[0] == 2 else warp_matrix
    warp_3x3 = (np.linalg.inv(S_mov) @ warp_3x3 @ S_ref).astype(np.float32)

    # Apply the transformation to the full-resolution image, and to a mask of ones to see which pixels it covers
    if handheld:
        def warp(img):
            return cv2.warpPerspective(img, warp_3x3, (full_w, full_h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        def warp(img):
            return cv2.warpAffine(img, warp_3x3[:2], (full_w, full_h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    aligned = warp(image_to_align)

    valid_mask = warp(np.ones(image_to_align.shape[:2], dtype=np.float32))
    mask = (valid_mask >= 0.999).astype(np.uint8)

    # Print the estimated motion for debugging
    if display:
        rotation = np.degrees(np.arctan2(warp_3x3[1, 0], warp_3x3[0, 0]))
        zoom = np.sqrt(abs(np.linalg.det(warp_3x3[:2, :2])))
        print(f"Estimated rotation: {rotation:.4f} degrees, shift: ({warp_3x3[0, 2]:.1f}, {warp_3x3[1, 2]:.1f}) px"
              + (f", zoom: {zoom:.4f}" if handheld else ""))

    return aligned, mask

def crop_common_region(images, masks):
    """
    Crop all aligned images to their shared valid region.
    """

    # Intersection of all valid pixel masks
    common_mask = np.logical_and.reduce(masks)

    rows, cols = np.where(common_mask)

    y_min, y_max = rows.min(), rows.max() + 1
    x_min, x_max = cols.min(), cols.max() + 1

    # Apply identical crop coordinates to every image
    cropped_images = [
        img[y_min:y_max, x_min:x_max]
        for img in images
    ]

    return cropped_images

def display_overlay(images, titles=None, alpha=0.5, scale=0.3):
    if titles is None:
        titles = [f"Image {i+1}" for i in range(len(images))]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Downscale for faster visualization
    display_images = [
        rescale(img, scale, anti_aliasing=True, channel_axis=-1)
        if img.ndim == 3 else
        rescale(img, scale, anti_aliasing=True)
        for img in images
    ]

    # Normal exposure
    axes[0].imshow(display_images[0])
    axes[0].set_title(titles[0])
    axes[0].axis("off")

    # Overlay
    axes[1].imshow(display_images[0], alpha=1.0)
    for img in display_images[1:]:
        axes[1].imshow(img, alpha=alpha)

    axes[1].set_title("Alignment Overlay")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()
def align_exposures(images, reference_index=0, scale=0.5,
                    max_iterations=1500, epsilon=1e-6,
                    display=True, alpha=0.5, display_scale=0.3,
                    titles=None, handheld=False):
    """
    Aligns every exposure to images[reference_index] and crops them all to the area they share.
    handheld=False for tripod shots (shift + rotation), True for handheld shots (zoom, perspective,
    large shifts, different image sizes). See align_image.
    """
    start = time.perf_counter()
    if len(images) < 2:
        raise ValueError("At least two images are required.")

    if not 0 <= reference_index < len(images):
        raise ValueError("Invalid reference_index.")

    reference = images[reference_index]

    # Initialize aligned images and masks
    aligned_images = [None] * len(images)
    masks = [None] * len(images)

    # Reference image is already aligned
    aligned_images[reference_index] = reference
    masks[reference_index] = np.ones(
        reference.shape[:2], dtype=np.uint8
    )

    # Align every other image to the reference
    for i, img in enumerate(images):

        if i == reference_index:
            continue
        if display:
            print(f"\nAligning image {i + 1}/{len(images)}")

        aligned, mask = align_image(
            reference,
            img,
            scale=scale,
            max_iterations=max_iterations,
            epsilon=epsilon,
            display=display,
            handheld=handheld
        )

        aligned_images[i] = aligned
        masks[i] = mask

    # Crop all images to their common valid region
    final_images = crop_common_region(
        aligned_images,
        masks
    )

    # Optionally display alignment overlay
    if display:

        if titles is None:
            titles = [f"Image {i + 1}" for i in range(len(images))]

        # Put reference first for visualization only
        display_order = [reference_index] + [
            i for i in range(len(images)) if i != reference_index
        ]

        display_images = [
            final_images[i] for i in display_order
        ]

        display_titles = [
            titles[i] for i in display_order
        ]

        display_overlay(
            display_images,
            titles=display_titles,
            alpha=alpha,
            scale=display_scale
        )

    end = time.perf_counter()
    print(f"Align Images: {end - start:.4f} seconds")

    return final_images
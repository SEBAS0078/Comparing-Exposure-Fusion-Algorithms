# Comparing Exposure Fusion Algorithms

Sebastian Cruz and Anand Achit-Erdene

## Introduction

Exposing a picture correctly is tricky. A camera can only record a limited range of brightness in one shot, so for example, in a room with a window during a bright day, you can either expose for the room and the window/sky becomes overexposed, or expose for the window and the room becomes underexposed. Even automatic mode only picks a compromise, and some areas still end up over or underexposed, like the window on the left of Figure 1. Sliding brightness or contrast up in post processing is also not effective, as it will push up/down areas that were already correctly exposed. 

<table>
<tr><td align="center">Normal exposure</td><td align="center">Our Mertens fusion</td></tr>
<tr>
<td><img src="figures/room1_normal.jpg" width="280" alt="A dorm room at a normal exposure. The room is visible, but the window is so bright that the sky is nearly white."></td>
<td><img src="figures/room1_mertens.jpg" width="280" alt="The same dorm room after Mertens fusion. The window now shows gray clouds, trees and buildings in the distance, and the room keeps its detail."></td>
</tr>
</table>

*Figure 1. One of our dorm room scenes: a single normal exposure (left), and our implementation of Mertens et al. (2007) fusing several exposures of the same scene (right).*

Multi-exposure photography and exposure fusion algorithms can get around this by quickly taking several photos of the same scene at different exposure times. Then "combine" or "fuse" those exposures to bring out the higher dynamic range in the scene. Our proposal was to come up with our own rule for picking that "best" pixel on each exposure that is used in the fusing process, but we found that there are well-known algorithms that already do this, and we wanted to understand how they define a "better" exposure/pixel and what they assume about the photos their algorithms use. **So we changed the goal of our project.** We implemented three of these early algorithms ourselves, to understand how they work and look for gaps we could fill. Finally we compare them on various areas: Inputs, Process, and Result. 

These algorithms use the data in the exposures in different ways. Debevec and Malik (1997) and Robertson, Borman and Stevenson (2003) **use them to reconstruct the camera's response curve**, the function that maps light to pixel values. A pixel receives the same light in every exposure, so the different values it records across exposure times let us recover the curve. Undoing that curve gives a radiance map, an estimate of the real light of the scene. The exposures do get merged here too, since each pixel's radiance is a weighted average of the estimates from every exposure, but what gets averaged is light in the scene instead of pixel values. The radiance map covers a far wider range than a screen can show, so a final tone mapping step compresses it into a displayable image. Mertens, Kautz and Van Reeth (2007) skip the radiance map and tone mapping steps and **blend the exposures' pixel values directly**, weighting each pixel of each exposure by different metrics.

Running all three showed us where each paper's assumptions break, and we implemented some changes to account for that. We also relied on Burt and Adelson (1983) for image pyramids and Durand and Dorsey (2002) and Reinhard et al. (2002) for tone mapping. We tested on our own dorm room photos and an office scene from the Funt HDR dataset (Funt & Shi, 2010).

The project fits our image processing course as it involves filtering, image pyramids and alignment from class. We also just found the idea of combining the "good" pixels of several exposures into one "better" image really interesting. 

## Methods

### Overview

All the code is in Python: 
- `Scripts/align.py` lines up the exposures.
- `Scripts/Debevec.py` implements the Debevec algorithm.
- `Scripts/Robertson.py` implements the Robertson algorithm.
- `Scripts/Mertens.py` implements the exposure fusion algorithm.
- `project.ipynb` runs them in order.


We wrote the algorithms ourselves instead of using OpenCV's built-in versions (`createMergeDebevec`, `createMergeMertens`), because we wanted to understand them well enough to see where we could improve them. 

### Libraries
Libraries handle the lower-level work. NumPy does the array math and the least squares solve, and OpenCV does the fast image operations, like ECC alignment, the Laplacian, the pyramids, the bilateral filter and lookup tables. scikit-image makes the grayscale, downscaled copies we align, Pillow reads the exposure times from the EXIF data, and Matplotlib shows and saves the images.

### Alignment

All three methods combine the photos pixel by pixel, they assume the exposures line up exactly, which can be tricky because even on a tripod the camera can shift or rotate slightly between shots. Another complication with alignment is that the exposures look different due to the brightness levels, so we can't compare pixel values directly. We use ECC (Enhanced Correlation Coefficient) alignment, which finds the motion that makes two images most correlated. Correlation doesn't change when one image is a brighter or higher-contrast version of the other, so ECC can match exposures that are far apart in brightness.

Alignment wasn't the main focus of our project, but it was an important step, so for this we **relied on OpenCV's built-in functions and got help from AI to write the code**. `align_exposures` finds the shift and rotation of each exposure relative to a reference, first on half-size grayscale copies for speed. It applies the motion to the full-resolution color images, crops them all to the area they share so there are no black borders, and shows them overlaid, so we can easily spot a bad alignment as doubled edges. A `handheld` option, one of our stretch goals, first matches ORB features and fits a homography with RANSAC, since a handheld camera moves too far for ECC alone. All our results use the tripod mode.

### Debevec and Malik (1997)

The main idea here is to recover the camera's response curve, the function a camera uses to turn light in the scene into pixel values. We do not know this curve as it is not published by manufacturers, plus other parts of the pipeline like tone curves and JPEG processing affect it in unpredictable ways. Once we recover the curve we can undo it and get the real light in the scene (the radiance) and use that to create a final image with a higher dynamic range. 

The paper writes the value of pixel $i$ in exposure $j$ as $Z_{ij} = f(E_i\,\Delta t_j)$, where $f$ is the camera's response curve, $E_i$ is the radiance and $\Delta t_j$ is the exposure time. Since $f$ only goes up we can invert it, and taking the log turns the product into an easier sum. Calling $g = \ln f^{-1}$, the log of the inverse response curve, which takes a pixel value back to the log of the light that produced it,

$$g(Z_{ij}) = \ln E_i + \ln \Delta t_j$$

Pixel values go from 0 to 255, so $g$ is a table of 256 unknowns, and one unknown $\ln E_i$ per pixel we sample, and least squares solves the whole linear system. A pixel has the same $E_i$ in every exposure, so the different values the camera records for it tell us how far apart $g$ has to be at those values. The paper adds a "hat" weight, $w(z) = \min(z,\ 255 - z)$, so values near 0 or 255 count less, since they're probably clipped. It also adds a smoothness penalty scaled by $\lambda$, so the curve can't wobble where there's little data. The radiance map is then the hat-weighted average of every exposure's estimate, so each pixel mostly comes from the photos where it's well exposed.

After reading the exposure times from the EXIF data, `produce_final_image` runs four steps:

1. `prepare_Z` picks the sample pixels. The solve only needs enough pixels to cover every brightness value, and the paper picked them by hand. We automated this with stratified sampling, two pixels for every brightness value in each channel, about 1,500 in total. [Issues and our changes](#issues-and-our-changes) explains why.
2. `Debevec` solves for $g$ with `np.linalg.lstsq`. It's a direct translation of `gsolve.m`, the Matlab code at the end of the paper, except that we solve one curve for all three channels, with $\lambda = 100$. [Issues and our changes](#issues-and-our-changes) explains both changes.
3. `compute_hdr` builds the radiance map, with three changes of ours. Each pixel uses one weight for all three channels, values within 5 levels of 0 or 255 count as clipped, and pixels clipped in every exposure are read from the shortest one as a lower bound and marked as guessed.
4. `tone_map` makes the radiance map displayable.

The paper only shows the log of the radiance map, but our dorm scene covers a range of about 3,800:1, so our `tone_map` follows Durand and Dorsey (2002). A bilateral filter, which is a blur that doesn't cross strong edges, splits the log brightness into a base layer with the big differences, like the window against the room, and a detail layer with the texture. Only the base gets compressed, so the window fits on screen while the trees in it keep their contrast.

### Robertson, Borman and Stevenson (2003)

Robertson et al. start from the same idea as Debevec: a pixel receives the same light in every exposure, so the different values it records across exposure times tell us the camera's response curve. The difference is in how they solve for it. Instead of working in log space and solving one big system with a smoothness penalty, **they treat it as a noisy measurement problem and alternate between two much simpler estimates** until the curve stops changing.

They call the inverse response curve $I$, which takes a pixel value back to the exposure that produced it, so for pixel $j$ in exposure $i$

$$I(Z_{ij}) = t_i\,x_j + \text{noise}$$

where $t_i$ is the exposure time and $x_j$ is the radiance. Like Debevec's $g$, $I$ is a table of 256 values. We don't know $I$ or $x$, but if we fix one of them, the best value of the other is just a weighted average:

$$x_j = \frac{\sum_i w(Z_{ij})\, t_i\, I(Z_{ij})}{\sum_i w(Z_{ij})\, t_i^2} \qquad\qquad I(m) = \frac{1}{|E_m|}\sum_{(i,j) \in E_m} t_i\, x_j$$

where $E_m$ is every pixel and exposure where the camera recorded the value $m$. After each round $I$ is rescaled so that $I(128) = 1$, since the curve is only known up to a scale factor. The weight is a Gaussian centered on mid-gray, $w(z) = \exp\left(-4\,\frac{(z - 127.5)^2}{127.5^2}\right)$, so values near 0 or 255 count less. The $t_i^2$ comes from their noise model: a longer exposure collected more light, so its estimate of $x_j$ is less noisy and counts for more. That's the main difference from Debevec, whose radiance map weights every exposure by $w$ alone.

`produce_robertson_image` runs four steps:

1. `sample_pixels` picks 50,000 random pixel locations and pools the three channels, so the curve is fit on 150,000 samples. In Debevec every sample adds a column to the matrix, so it has to stay small. Here the updates are just sums, so we can afford many more samples and don't need stratified sampling. Like our Debevec, we solve one curve for all three channels.
2. `robertson_response` starts from a linear curve and alternates the two updates until the curve changes by less than $10^{-8}$, for at most 50 rounds. On the office scene it stops after 21. It drops samples that are clipped in every exposure, since they say nothing about the curve, and fills in pixel values that never show up in the samples from their neighbors.
3. `robertson_radiance` runs the $x_j$ formula on every pixel to build the radiance map. It reuses two of our Debevec changes: each pixel uses one weight for all three channels, its worst channel's, and a channel clipped in every exposure is read from the shortest exposure as a lower bound (or the longest as an upper bound if it's black).
4. `tone_map_reinhard` makes the radiance map displayable with Reinhard et al.'s (2002) global operator, which compresses the brightness and keeps each pixel's color ratios.

From the paper we kept the model, the Gaussian weight, the $t_i^2$ factor, the two alternating updates and the $I(128) = 1$ scale. Our main change is the weight. The paper's Gaussian never reaches 0, so with the $t_i^2$ factor a blown-out pixel in the long exposure could still outvote a good one in the short exposure. **We set the weight to 0 within 5 levels of 0 or 255**, the same clipping rule as our Debevec, and [Robertson's weights](#robertsons-weights) explains why. One thing to keep in mind when comparing results: Robertson uses a simple global tone mapper, not the Durand and Dorsey one we use for Debevec, so some of the difference in how the two look comes from the tone mapping and not from the curve.

### Mertens, Kautz and Van Reeth (2007)

Mertens et al. skip the radiance map and "keep"/merge only the "best" parts of each exposure. Under- and overexposed areas tend to be flat and colorless, so every pixel of every exposure gets three scores:

- Contrast $C$: the absolute value of a Laplacian filter on the grayscale image, which is high on edges and texture.
- Saturation $S$: the standard deviation of R, G and B, which is low for washed-out colors.
- Well-exposedness $E$: how close each channel is to 0.5(the middle in an image with float values), using a Gaussian with $\sigma = 0.2$, multiplied across the channels.

The scores are multiplied, so a pixel $ij$ of exposure $k$ has to do well on all three at once:

$$W_{ij,k} = C_{ij,k}^{\,w_C} \times S_{ij,k}^{\,w_S} \times E_{ij,k}^{\,w_E}$$

The exponents $w_C$, $w_S$ and $w_E$ set how much each measure matters. An exponent of 0 turns a measure off, so we can prioritize some qualities over others. We use 1 for all three. The weights are then normalized to sum to 1 at each pixel, and the fused image is the weighted average of the exposures. The raw scores have no fixed scale, so without this a pixel that scores high in every exposure would come out brighter than any of them. With weights that sum to 1, each fused pixel stays between the values of the exposures, and the weights only decide how much each exposure contributes. 

Done pixel by pixel, which is our `blend_naive`, this leaves the image full of noise, because the weights can jump between neighboring pixels. **So the paper blends with pyramids** (Burt & Adelson, 1983). Each exposure becomes a Laplacian pyramid, which holds its detail at every scale, and each weight map becomes a Gaussian pyramid of blurred copies. The weighted average is taken at every level, and the levels are collapsed back into one image. At the coarse levels the weights are blurred enough that the flicker averages out, while the fine detail still comes from whichever exposure has it.

`fuse_exposures` runs six steps:

1. `build_W` computes the three scores and the normalized weights for every pixel of every exposure, with a small fix for rounding errors in flat areas that we explain in [Issues and our changes](#issues-and-our-changes).
2. `number_of_layers` picks how many levels to use, so that the smallest level is about 16 pixels across.
3. `laplacian_pyramid` builds the Laplacian pyramid of each exposure with OpenCV's `pyrDown` and `pyrUp`, which use the same small blur as Burt and Adelson.
4. `weight_pyramids` builds the Gaussian pyramid of each weight map. Blurring keeps the weights summing to 1 at every level, so they don't need to be normalized again.
5. `blend_pyramids` takes the weighted average of the exposures at each level.
6. `collapse` rebuilds the image from the smallest level up and clips it to [0, 1], since adding the detail back can overshoot a little at strong edges.

### Interface and testing

There's no graphical interface. To run it, install the libraries with `pip install -r requirements.txt` and open `project.ipynb` in Jupyter. Each scene's exposures (JPEGs with their EXIF data) are in their own folder in `images/`: `funt_office`, `room1` and `room2`. We set `scene` at the top of the notebook to one of these folders and run it from top to bottom, and it saves its results as PNGs in the same folder. It sorts the exposures by exposure time, aligns them, and runs Debevec, Robertson and Mertens, with $\lambda$ and the three exponents as parameters, showing and saving each result and printing how long every step took.

To test the pieces, we collapsed a Laplacian pyramid without blending and got the original image back, with a maximum error around $10^{-7}$ from float32 rounding. After every speedup we compared the new output with the old one. Mertens changed by less than half a percent on average, and Debevec by at most 1 out of 255 on a handful of pixels. For Robertson, `synthetic_test` fits the curve on a fake camera whose curve we know, which is how we checked our change to its weights.

## Results

### Test scenes

The office scene from the Funt HDR dataset has five exposures one stop apart (Figure 2), and less than 1% of the window is clipped in the shortest one. Our dorm room has three exposures two stops apart, and part of its sky is clipped even in the shortest one, so it's the harder test.

<table>
<tr><td align="center">1/60 s</td><td align="center">1/15 s (normal)</td><td align="center">1/4 s</td></tr>
<tr>
<td><img src="figures/funt_office_1-60s.jpg" width="250" alt="Office at 1/60 s. The room is almost black, but the building outside the window is clearly visible."></td>
<td><img src="figures/funt_office_1-15s.jpg" width="250" alt="Office at 1/15 s, the normal exposure. The cabinet and desk are dark brown and the window is bright and pale."></td>
<td><img src="figures/funt_office_1-4s.jpg" width="250" alt="Office at 1/4 s. The room is well lit, but the window is blown out to white."></td>
</tr>
</table>

*Figure 2. Three of the five office exposures. Each one only shows part of the scene well.*

### Debevec

<table>
<tr><td align="center">Normal exposure</td><td align="center">Log of the radiance map</td><td align="center">Our tone mapping</td></tr>
<tr>
<td><img src="figures/funt_office_1-15s.jpg" width="250" alt="Office normal exposure, with a dark cabinet and desk and a pale window."></td>
<td><img src="figures/funt_office_debevec_log.jpg" width="250" alt="Log of the radiance map. Everything is visible, including the building outside, but the whole image is flat and hazy with no real blacks."></td>
<td><img src="figures/funt_office_debevec.jpg" width="250" alt="Our tone mapped Debevec result. Deep blacks, visible wood grain on the cabinet, and a strongly colored orange building outside the window."></td>
</tr>
</table>

*Figure 3. Debevec and Malik on the office scene, displayed the way the paper does it (middle) and with our tone mapper (right).*

The log of the radiance map, which is how the paper displays it, keeps detail everywhere, but it looks flat and hazy. Our tone mapping adds strong blacks and improves contrast. It also pushes too far: the building turns orange and the space under the desk stays very dark, which looks slightly unrealistic to us. That comes from our tone mapper as much as from Debevec's method, since both images come from the same radiance map.

### Mertens

<table>
<tr><td align="center">Normal exposure</td><td align="center">Naive blend</td><td align="center">Pyramid blend</td></tr>
<tr>
<td><img src="figures/funt_office_1-15s.jpg" width="250" alt="Office normal exposure, with a dark cabinet and desk and a pale window."></td>
<td><img src="figures/funt_office_mertens_naive.jpg" width="250" alt="Naive Mertens blend of the office. Bright and well exposed overall, with a grainy texture over the whole image."></td>
<td><img src="figures/funt_office_mertens.jpg" width="250" alt="Pyramid Mertens blend of the office. Bright, saturated and clean, with the building still visible through the window."></td>
</tr>
</table>

*Figure 4. Mertens et al. on the office scene: the normal exposure (left), blending pixel by pixel (middle) and with pyramids (right).*

The naive blend picks sensible exposures, but it's covered in salt and pepper noise. We turned the measures off one at a time and we spotted why. Well-exposedness alone gives a clean result, since a pixel's brightness changes smoothly across a region. The problem was saturation, which on flat/same color surfaces it's close to 0 in every exposure, so it mostly measures color noise in those areas, after normalizing, say 0.004 against 0.002 still means twice the weight. Contrast is the worst, since the Laplacian treats sensor noise and JPEG artifacts as real detail. **The pyramid blend keeps the same exposure choices without the noise**, and it's our best result in our opinion. 

### Robertson

<table>
<tr><td align="center">Normal exposure</td><td align="center">The paper's weights</td><td align="center">Our weights</td></tr>
<tr>
<td><img src="figures/room2_normal.jpg" width="250" alt="Dorm room normal exposure. The window is blown out to nearly white and the photo wall on the right is pale blue."></td>
<td><img src="figures/room2_robertson_paper.jpg" width="250" alt="Robertson with the paper's weights on the dorm room. The whole image is pale and low in contrast, and the window is washed out to almost white."></td>
<td><img src="figures/room2_robertson.jpg" width="250" alt="Robertson with our weights on the dorm room. Bright and evenly lit, the sky in the window is cyan with flat bands of cloud, and the photo wall on the right glows blue."></td>
</tr>
<tr>
<td><img src="figures/room2_window_normal.jpg" width="250" alt="Close-up of the window in the normal exposure. The sky is almost white."></td>
<td><img src="figures/room2_window_robertson_paper.jpg" width="250" alt="Close-up of the window with the paper's weights. The sky and the trees are washed out to nearly white, with a cyan fringe around the window frame."></td>
<td><img src="figures/room2_window_robertson.jpg" width="250" alt="Close-up of the window with our weights. The sky is cyan with flat, banded clouds, and the trees are clearly visible."></td>
</tr>
</table>

*Figure 5. Robertson et al. on the dorm room, with the paper's weights (middle) and with ours, which give clipped values zero weight (right). Bottom: a close-up of the window.*

With the paper's weights, the window washes out to almost white and the whole room looks flat. The paper's Gaussian weight never reaches 0, and Robertson multiplies it by $t^2$, so in the window, where the 1/2 s exposure is blown out, its clipped values still outvote the 1/30 s exposure that actually recorded the sky. **With clipped values at zero weight, the sky comes from the short exposure and keeps its blue.** [Issues and our changes](#robertsons-weights) goes through the numbers.

<table>
<tr><td align="center">Debevec</td><td align="center">Robertson, Reinhard tone mapping</td><td align="center">Robertson, our tone mapping</td></tr>
<tr>
<td><img src="figures/funt_office_debevec.jpg" width="250" alt="Our tone mapped Debevec result. Deep blacks, visible wood grain on the cabinet, and a strongly colored orange building outside the window."></td>
<td><img src="figures/funt_office_robertson.jpg" width="250" alt="Robertson result on the office. Soft and low in contrast, with no deep blacks. The room and the building outside the window are both visible, but pale and hazy."></td>
<td><img src="figures/funt_office_robertson_durand.jpg" width="250" alt="Robertson's radiance map through our Durand and Dorsey tone mapper. Almost identical to the Debevec result, with deep blacks, wood grain on the cabinet and an orange building outside the window."></td>
</tr>
</table>

*Figure 6. The office scene: our Debevec result (left), Robertson with the Reinhard tone mapper we use for it (middle), and the same Robertson radiance map through the Durand and Dorsey tone mapper we use for Debevec (right).*

Our Robertson result looks soft and hazy next to Debevec, but that's mostly the tone mapper. Through the same tone mapper as Debevec, Robertson's radiance map gives an image within 2.8 out of 255 of Debevec's on average, against 21 out of 255 with Reinhard's. So on this scene, **the two methods recover almost the same radiance map, and the tone mapper decides most of how the result looks.**

<p align="center"><img src="figures/room2_curves.png" width="600" alt="Plot of pixel value against log exposure for three response curves from the dorm room. Debevec's curve is smooth. Robertson's curve with our weights follows it closely and rises a little more steeply above about 180. Robertson's curve with the paper's weights wobbles and bends back down above about 230."></p>

*Figure 7. The response curves recovered from the dorm room, set to 0 at pixel value 128. Our Robertson curve is only drawn where our weights aren't 0.*

The curves compare the two methods without any tone mapping. Debevec and our Robertson agree closely up to about 180 and drift apart a little at the bright end, where the dorm room has the least unclipped data. With the paper's weights, Robertson's curve wobbles and turns down above about 230, which would mean brighter pixels came from less light. On a fake camera with a known curve and our dorm room's exposure times (`synthetic_test`), the paper's weights put the curve off by up to about 130% and ours by up to 15%. With the office's five exposures it's about 50% against under 1%.

### Comparing the 3

<table>
<tr><td align="center">Normal exposure (1/8 s)</td><td align="center">Debevec</td><td align="center">Mertens</td><td align="center">Robertson</td></tr>
<tr>
<td><img src="figures/room2_normal.jpg" width="190" alt="Dorm room normal exposure. The window is blown out to nearly white and the photo wall on the right is pale blue."></td>
<td><img src="figures/room2_debevec.jpg" width="190" alt="Debevec result on the dorm room. More contrast overall, the window is still pale, and the photo wall on the right is a strong blue."></td>
<td><img src="figures/room2_mertens.jpg" width="190" alt="Mertens result on the dorm room. The window shows a blue sky with clouds and detailed trees, and the room looks natural."></td>
<td><img src="figures/room2_robertson.jpg" width="190" alt="Robertson result on the dorm room. Bright and evenly lit, the sky in the window is cyan with flat bands of cloud, and the photo wall on the right glows blue."></td>
</tr>
</table>

<table>
<tr><td align="center">Shortest (1/30 s)</td><td align="center">Normal</td><td align="center">Debevec</td><td align="center">Mertens</td><td align="center">Robertson</td></tr>
<tr>
<td><img src="figures/room2_window_short.jpg" width="150" alt="Close-up of the window in the shortest exposure. The sky is a saturated blue with clouds, and the room around it is dark."></td>
<td><img src="figures/room2_window_normal.jpg" width="150" alt="Close-up of the window in the normal exposure. The sky is almost white."></td>
<td><img src="figures/room2_window_debevec.jpg" width="150" alt="Close-up of the window in the Debevec result. The sky is pale with faint clouds."></td>
<td><img src="figures/room2_window_mertens.jpg" width="150" alt="Close-up of the window in the Mertens result. The sky is light blue with visible clouds."></td>
<td><img src="figures/room2_window_robertson.jpg" width="150" alt="Close-up of the window in the Robertson result. The sky is cyan with flat, banded clouds."></td>
</tr>
</table>

*Figure 8. Our dorm room scene. Top: the normal exposure and the three results. Bottom: a close-up of the window, where part of the sky is clipped in every exposure.*

**In all scenes we tested, Mertens gives the better image in our opinion.** The sky keeps some of its natural blue and elements in the window, like the trees have more detail. While the room overall keeps its nice brightness and has a bit more contrast. Debevec improves the contrast too, but its window lacks detail and the light reflecting off the photo wall turns a strong blue, it overall gives a less natural-looking result. Robertson is the brightest and flattest of the three, with a cyan sky and flat bands of cloud, but Figure 6 shows that's mostly its global tone mapper.

#### Inputs

All three need aligned exposures of a still scene that together cover its whole range. Debevec and Robertson also need every exposure time, and they assume things camera JPEGs don't really meet: that a pixel value depends only on the light at that pixel in that channel, which sharpening and color processing break, and that every pixel is well exposed in at least one photo. Mertens only needs the images.

#### Process and time

After we optimized both, Debevec and Mertens took about the same time on our dorm photos (6.1 s and 6.2 s, a gap within how much our run times varied), but for different reasons. Debevec solves its curve from about 1,500 samples, so that step costs the same at any resolution, and about 70% of its time goes into building and tone mapping the radiance map. Mertens scores and blends every pixel of every exposure, so its time grows with the resolution and the number of exposures.

Robertson was the fastest. In one run of all three on a different laptop than the numbers above, it took 2.5 s, against 3.6 s for Debevec and 2.8 s for Mertens. Like Debevec, it fits its curve on samples, 50,000 random pixels, which takes a fraction of a second, and most of its time goes into building the radiance map. Its global tone mapper is also much cheaper than our local one.

#### Outputs

Debevec and Robertson produce something Mertens doesn't, the radiance map itself. Since its values are proportional to the real light, it's useful for more than making a nice picture. The Debevec paper uses it to light computer-generated objects so they match a real scene, to add realistic motion blur, and to measure how much light there actually is in the scene. It's also very tunable, since the final image depends on the tone mapper, so a better tone mapper than ours could get a better image out of the same radiance map.

Mertens gives a good picture directly with very little tweaking, but its result has no connection to the actual amount of light. It's just a well exposed picture, so it can't be used for any of that.

All three are better than raising the exposure or contrast of a single photo. They pick the best exposure for each area automatically, while a slider in a photo editor changes the entire image, including the areas that were already correctly exposed, so to get a similar result we would have to mask each area by hand. Even with masks, some areas can't be fixed. The parts of the normal exposure that are blown out, either pure black or pure white, have lost their detail, because the camera never recorded it. No amount of editing can bring that back, but fusion can, since the other exposures captured it.

## Issues and our changes

Most of what went wrong came from the same place: **the papers assume clean measurements, and our photos are camera JPEGs that have been clipped, sharpened and color processed**. Some problems were our own mistakes, like how we took the photos or our first attempts at a fix. Others came from the papers assuming things our photos don't meet.

### Taking the photos

We had to reshoot some of our photo sets because the window wasn't captured well. In one set, two exposures were only a third of a stop apart, which left Debevec almost no data for the bright end of its curve. This is the set used in figure 1. We didn't replace every set with a problem, though. In the dorm room scene we use in our results, part of the sky is clipped even in the shortest exposure. That can happen with any real scene, and we wanted our code to work on whatever photos it's given, so we changed the algorithm to handle pixels that are clipped in every exposure, which the next part explains. 

### Picking the sample pixels

Debevec's solve doesn't need the whole image, only enough pixels to cover every brightness value. With $N$ pixels and $P$ exposures the paper asks for $N(P-1) > Z_{max} - Z_{min}$, which for our three exposures is at least 128 pixels. It also says the pixels should have "a reasonably even distribution of pixel values", be spread out over the image, and come from areas with little variation, so the light is about the same across each pixel. Debevec and Malik picked these pixels "by hand" and noted that it "could easily be automated."

To automate this, we first tried a uniform grid of about 128 points, but some brightness values barely showed up. For those values the curve was mostly a guess from the smoothness term, so it wobbled. So we switched to stratified sampling. From a random pool of 200,000 pixels in the middle exposure, we take two pixels for every brightness value from 0 to 255 in each channel, about 1,500 in total, so every part of $g$ has real data. We don't check for areas with little variation, but picking at random from the whole image keeps the samples spread out. We also raised $\lambda$ from 10 to 100, since a stronger smoothness penalty keeps the curve from wobbling where there's still little data.

### Clipping and color in bright areas

Most of our Debevec problems showed up in the window, where part of the sky is clipped in every exposure. The paper assumes every pixel is well exposed in at least one photo, so for these pixels it had no real usable measurement. Our first full run gave a yellow/green sky because our first attempt at solving this copied the nearest valid pixel, which turned out to be the dark window frame. Reading those pixels from the shortest exposure instead gives a lower bound on their real light, and our tone mapper fades them toward white instead of making up a color. JPEG compression also scatters blown-out areas across values like 250 to 254, which the hat weight still trusts, so we now treat anything within 5 levels of 0 or 255 as clipped.

Another difference is that the paper solves a separate curve for each channel, and where most values are clipped, red's curve flattened out and turned white highlights blue. Solving a single curve from the samples of all three channels keeps highlights neutral and gives the solve three times the data.

### Tone mapping

The paper doesn't cover tone mapping, it simply shows the log of the radiance map. Tone mapping wasn't the focus of our project, which was merging the exposures, so like alignment we delegated most of it to AI. It still took a long time, since each version fixed one problem, but introduced another. The first version came out dark and washed out, since the bright window set its scale and it compressed each channel separately. A global operator kept the colors right but never reached a real black, so we added a black point and an S-curve. Because it's global, it also turned bright windows into a white glow, which is why we moved to Durand and Dorsey's local method, which keeps the detail. Clipping each channel at 1 then gave bright areas a weird tint, so now we scale the whole pixel down instead.

### Choosing the number of pyramid levels

The image pyramids and the weight pyramids need the same number of levels so they line up, and the right number depends on the size of the photos. More levels separate the detail at more scales, which leaves fewer visible halos, but past a point the levels are just a few pixels and only cost time. Instead of picking the number by hand for every scene, we introduced a function `number_of_layers` that halves the short side of the image until it's about $t = 16$ pixels to pick this number automatically:

$$\text{halvings} = \left\lfloor \log_2 \frac{\min(H, W)}{t} \right\rfloor + 1$$

The pyramids then have one more level than that, the image at full size. For our 3,456 pixel tall dorm photos that's 8 halvings, so 9 levels, down to a smallest level of about 14 pixels. We chose 16 because it gave good results and a good run time, but it can be changed.

### Slow pipelines

At first Mertens took about 37 s and Debevec about 12 s. Which was surprising as we expected the opposite, as Mertens skips some of Debevec's steps. Profiling showed that the time went into library calls on full-resolution images, not into our loops. For example, scikit-image's `resize` also interpolated along the color axis, in float64. Switching to OpenCV's pyramids brought most of the gain for Mertens, and in `build_W` we moved to float32, computed saturation with integer math, and computed well-exposedness with a lookup table of the 256 possible pixel values instead of calling `exp` on every pixel. Mertens went down to about 6 s. If we had only optimized Mertens, though, comparing the times would mostly show which pipeline we worked harder on, so we did the same for Debevec, which now also takes about 6 s. Both outputs stayed the same, within half a percent for Mertens and 1 out of 255 for Debevec.

### Robertson's weights

Robertson's weight is a Gaussian that never reaches 0, so a value of 255 still gets about 2% of the weight of a perfect mid-gray. On its own that would be small, but Robertson also multiplies each exposure's weight by $t^2$. In our dorm room, that gives a clipped value in the 1/2 s exposure about four times the weight of a perfectly exposed value in the 1/30 s one. So the blown-out window outvoted the exposure that actually recorded the sky, which washed it out (Figure 5) and bent the bright end of the curve (Figure 7). Setting the weight to 0 within 5 levels of 0 or 255, the same rule as our Debevec, fixed both.

To check the change without relying on how the images look, we wrote `synthetic_test`. It makes a fake camera with a known gamma curve that clips at 255, adds a little noise, and fits Robertson's curve to it with both weights. With our dorm room's exposure times, a quarter of the long exposure is clipped, and the paper's weights put the curve off by up to about 130% between pixel values 30 and 249, while ours stay within 15%. Part of what's left of our error comes from stopping at 50 rounds: the curve converges slowly, and on the dorm room it was still changing slightly when it hit that cap, while on the office it stopped after 21.

### Robertson's tone mapping

We used Reinhard's global operator for Robertson because it was simple, but it makes Robertson look worse than it is. Through our Durand and Dorsey tone mapper, Robertson and Debevec look almost the same (Figure 6). We kept Reinhard in the main results since it's the version we built first, so the fair comparison between the two methods is the curves in Figure 7, not the images.

## Accessibility

Because of the nature of the project our results are entirely visual, which raises a problem.

Naturally, we judge quality of the images only by eye, so a blind or low-vision person can't check our claim that Mertens looks better. Ideally, we'd fix this by incorporating metrics next to every result, like its mean contrast, saturation and well-exposedness,  its percentage of clipped pixels, and standardized metrics like MEF-SSIM. For this report, **we added alt text to every figure** so a screen reader can describe it.

## Ethical implications

A fused, tone mapped photo looks like a single shot, but it combines several pictures, processes every area differently and carries a tone mapper's modifications in brightness and contrast. Someone could reasonably think that's what the place looks like in person, like a real estate listing that shows a room brighter and more evenly lit than it really is. Amateur photographers might also compare their own photos with fused ones and think, unfairly and unknowingly, that their camera, or their skill is the problem. As with photo editing in general, **the answer is to disclose clearly how the image was made**.

For images used as evidence or data, the stakes are higher. Cromey (2010) asks that scientific images keep their original data, and treats changes applied to only one area of an image as questionable, which is exactly what fusion does on purpose. So a fused image should only be used as data if that's disclosed and the original exposures are kept. Our code already tracks the pixels that were clipped in every exposure and fades them toward white instead of inventing a color, and that mask could be shown to the viewer.

On the other hand, fusion can bring a photo closer to what a person actually saw. Our eyes adapt as we look around, so in the dorm room we can see clearly both the trees outside and the details of the room, while a single exposure can only record one of them well. So increasing the dynamic range, the way these methods do, can sometimes make an image look more natural than any single exposure.

## Schedule

| Proposal plan (October) | What actually happened |
|---|---|
| Capture bracketed photos, about a day (Sebastian) | Took much longer. We reshot three photo sets to capture the window |
| Align and resize the exposures (Sebastian) | ECC alignment worked early |
| Define our own "best" pixel from exposure, contrast and detail (Both) | Replaced by implementing and comparing existing papers |
| Write the blending code together, expected to take the longest (Both) | Debevec took the longest, with 8 rounds of fixes. Then came Mertens, the speedups and Robertson |
| Stretch goals: ghost removal, handheld alignment, flash/no-flash, focus stacking (Both)| Moved to future work, except for a handheld option in the alignment code |

**The biggest change was the goal.** After reading the papers, it made more sense to understand the algorithms and where they break to see where we could add to this discourse. The other change was the timing. The proposal had no dates, so it was hard to tell when we were falling behind, and we didn't expect how long it takes to get one paper working on real camera JPEGs. If we did it again, we would set a date for each milestone and get one full pipeline running on our own photos early, since that's where most of the surprises were.

## Future work

Since these papers, phones have moved to burst merging, which aligns and merges many short frames in raw format, before any JPEG processing (Hasinoff et al., 2016). Deep learning methods help most with extreme exposures and moving objects (Kalantari & Ramamoorthi, 2017), and some even "recover" an HDR image from a single photo (Eilertsen et al., 2017). Newer doesn't automatically mean better, though, since the MEFB benchmark (Zhang, 2021) found that classic methods like Mertens stay competitive.

With more time, we would compare our implementations with these methods on the same scenes. A burst merge of the dorm room would show how much of our trouble came from using JPEGs, and a deep learning method could be tested on the clipped sky, where it might fill in a convincing sky the camera never recorded. We would score every result with MEFB's metrics, like MEF-SSIM (Ma et al., 2015), to take some of the ambiguity out of calling one image "better" simply by personal preference. 

## References

Burt, P. J., & Adelson, E. H. (1983). The Laplacian pyramid as a compact image code. *IEEE Transactions on Communications, 31*(4), 532–540.

Cromey, D. W. (2010). Avoiding twisted pixels: Ethical guidelines for the appropriate use and manipulation of scientific digital images. *Science and Engineering Ethics, 16*(4), 639–667.

Debevec, P. E., & Malik, J. (1997). Recovering high dynamic range radiance maps from photographs. In *Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '97)* (pp. 369–378). https://doi.org/10.1145/258734.258884

Durand, F., & Dorsey, J. (2002). Fast bilateral filtering for the display of high-dynamic-range images. *ACM Transactions on Graphics, 21*(3), 257–266.

Eilertsen, G., Kronander, J., Denes, G., Mantiuk, R. K., & Unger, J. (2017). HDR image reconstruction from a single exposure using deep CNNs. *ACM Transactions on Graphics, 36*(6), Article 178.

Funt, B., & Shi, L. (2010). The rehabilitation of MaxRGB. In *Proceedings of the IS&T Eighteenth Color Imaging Conference*. San Antonio, TX.

Hasinoff, S. W., Sharlet, D., Geiss, R., Adams, A., Barron, J. T., Kainz, F., Chen, J., & Levoy, M. (2016). Burst photography for high dynamic range and low-light imaging on mobile cameras. *ACM Transactions on Graphics, 35*(6), Article 192.

Kalantari, N. K., & Ramamoorthi, R. (2017). Deep high dynamic range imaging of dynamic scenes. *ACM Transactions on Graphics, 36*(4), Article 144.

Ma, K., Zeng, K., & Wang, Z. (2015). Perceptual quality assessment for multi-exposure image fusion. *IEEE Transactions on Image Processing, 24*(11), 3345–3356.

Mertens, T., Kautz, J., & Van Reeth, F. (2007). Exposure fusion. In *Proceedings of the 15th Pacific Conference on Computer Graphics and Applications (Pacific Graphics 2007)* (pp. 382–390). https://doi.org/10.1109/PG.2007.17

Reinhard, E., Stark, M., Shirley, P., & Ferwerda, J. (2002). Photographic tone reproduction for digital images. *ACM Transactions on Graphics, 21*(3), 267–276.

Robertson, M. A., Borman, S., & Stevenson, R. L. (2003). Estimation-theoretic approach to dynamic range enhancement using multiple exposures. *Journal of Electronic Imaging, 12*(2), 219–228.

Zhang, X. (2021). Benchmarking and comparing multi-exposure image fusion algorithms. *Information Fusion, 74*, 111–131.

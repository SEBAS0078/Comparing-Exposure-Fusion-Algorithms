# Comparing Exposure Fusion Algorithms

Sebastian Cruz and Anand Achit-Erdene

## Introduction

Exposing a picture correctly is tricky. A camera can only record a limited range of brightness in one shot, so for example, in a room with a window during a bright day, you can either expose for the room and the window/sky becomes overexposed, or expose for the window and the room becomes underexposed. Even automatic mode only picks a compromise, and some areas still end up over or underexposed, like the window on the left of Figure 1. Sliding brightness or contrast up in post processing is also not effective, as it will push up/down areas that were already correctly exposed. 

<table>
<tr>
<td><img src="figures/room1_normal.jpg" width="280" alt="A dorm room at a normal exposure. The room is visible, but the window is so bright that the sky is nearly white."></td>
<td><img src="figures/room1_mertens.jpg" width="280" alt="The same dorm room after Mertens fusion. The window now shows gray clouds, trees and buildings in the distance, and the room keeps its detail."></td>
</tr>
<tr><td align="center">Normal exposure</td><td align="center">Our Mertens fusion</td></tr>
</table>

*Figure 1. One of our dorm room scenes: a single normal exposure (left), and our implementation of Mertens et al. (2007) fusing several exposures of the same scene (right).*

Multi-exposure photography and exposure fusion algorithms can get around this by quickly taking several photos of the same scene at different exposure times. Then "combine" or "fuse" those exposures to bring out the higher dynamic range in the scene. Our proposal was to come up with our own rule for picking that "best" pixel on each exposure that is used in the fusing process, but we found that there are well-known algorithms that already do this, and we wanted to understand how they define a "better" exposure/pixel and what they assume about the photos their algorithms use. **So we changed the goal of our project.** We implemented three of these early algorithms ourselves, to understand how they work and look for gaps we could fill. Finally we compare them on various areas: Inputs, Process, and Result. 

These algorithms use the data in the exposures in different ways. Debevec and Malik (1997) and Robertson, Borman and Stevenson (2003) **use them to reconstruct the camera's response curve**, the function that maps light to pixel values. A pixel receives the same light in every exposure, so the different values it records across exposure times let us recover the curve. Undoing that curve gives a radiance map, an estimate of the real light of the scene. The exposures do get merged here too, since each pixel's radiance is a weighted average of the estimates from every exposure, but what gets averaged is light in the scene instead of pixel values. The radiance map covers a far wider range than a screen can show, so a final tone mapping step compresses it into a displayable image. Mertens, Kautz and Van Reeth (2007) skip the radiance map and tone mapping steps and **blend the exposures' pixel values directly**, weighting each pixel of each exposure by different metrics.

Running all three showed us where each paper's assumptions break, and we implemented some changes to account for that. We also relied on Burt and Adelson (1983) for image pyramids, Evangelidis and Psarakis (2008) for alignment, and Durand and Dorsey (2002) and Reinhard et al. (2002) for tone mapping. We tested on our own dorm room photos and an office scene from the Funt HDR dataset (Funt & Shi, 2010a, 2010b).

The project fits our image processing course as it involves filtering, image pyramids and alignment from class. We also just found the idea of combining the "good" pixels of several exposures into one "better" image really interesting. 

## Methods

### Overview

All the code is in Python: 
- `Scripts/align.py` lines up the exposures.
- `Scripts/Debevec.py`implements the Devebec algorithm
- `Scripts/Mertens.py` implements the exposure fusion algorithm.
- `project.ipynb` runs them in order:
<!-- Anand: add the Robertson script here -->


We wrote the algorithms ourselves instead of using OpenCV's built-in versions (`createMergeDebevec`, `createMergeMertens`), because we wanted to understand them well enough to see where we could improve them. 

### Libraries
Libraries handle the lower-level work. NumPy does the array math and the least squares solve, and OpenCV does the fast image operations, like ECC alignment, the Laplacian, the pyramids, the bilateral filter and lookup tables. scikit-image makes the grayscale, downscaled copies we align, Pillow reads the exposure times from the EXIF data, and Matplotlib shows and saves the images.

### Alignment

All three methods combine the photos pixel by pixel, they assume the exposures line up exactly, which can be tricky because even on a tripod the camera can shift or rotate slightly between shots. Another complication with a alignment is that the exposures look different due to the brightness levels, so we can't compare pixel values directly. We use ECC (Enhanced Correlation Coefficient) alignment, from Evangelidis and Psarakis (2008), which finds the motion that makes two images most correlated. Correlation doesn't change when one image is a brighter or higher-contrast version of the other, so ECC can match exposures that are far apart in brightness.

Alignment wasn't the main focus of our project, but it was an important step, so for this we **relied on OpenCV's built-in functions and got help from AI to write the code**. `align_exposures` finds the shift and rotation of each exposure relative to a reference, first on half-size grayscale copies for speed. It applies the motion to the full-resolution color images, crops them all to the area they share so there are no black borders, and shows them overlaid, so we can easily spot a bad alignment as doubled edges. A `handheld` option, one of our stretch goals, first matches ORB features (Rublee et al., 2011) and fits a homography with RANSAC (Fischler & Bolles, 1981), since a handheld camera moves too far for ECC alone. All our results use the tripod mode.

### Debevec and Malik (1997)

The main idea of here is to recover the camera's response curve, the function a camera uses to turn light in the scene into pixel values. We do not know this curve as it is not published by manufactures, plus other parts of the pipeline like tone curves and JPEG processing affect it in unpredictable ways. Once we recover the curve we can undo it and get the real light in the scene (the radiance) and use that to create a final image with a higher dynamic range. 

The paper writes the value of pixel $i$ in exposure $j$ as $Z_{ij} = f(E_i\,\Delta t_j)$, where $f$ is the camera's response curve, $E_i$ is the radiance and $\Delta t_j$ is the exposure time. Since $f$ only goes up we can invert it, and taking the log turns the product into an easier sum. Calling $g = \ln f^{-1}$, the log of the inverse response curve, which takes a pixel value back to the log of the light that produced it,

$$g(Z_{ij}) = \ln E_i + \ln \Delta t_j$$

Pixel values go from 0 to 255, so $g$ is a table of 256 unknowns, and one unknown $\ln E_i$ per pixel we sample, and least squares solves the whole linear system. A pixel has the same $E_i$ in every exposure, so the different values the camera records for it tell us how far apart $g$ has to be at those values. The paper adds a "hat" weight, $w(z) = \min(z,\ 255 - z)$, so values near 0 or 255 count less, since they're probably clipped. It also adds a smoothness penalty scaled by $\lambda$, so the curve can't wobble where there's little data. The radiance map is then the hat-weighted average of every exposure's estimate, so each pixel mostly comes from the photos where it's well exposed.

After reading the exposure times from the EXIF data, `produce_final_image` runs four steps:

1. `prepare_Z` picks the sample pixels. The solve doesn't need the whole image, only enough pixels to cover every brightness value. With $N$ pixels and $P$ exposures the paper asks for $N(P-1) > Z_{max} - Z_{min}$, which for our three exposures is at least 128 pixels. It also says the pixels should have "a reasonably even distribution of pixel values", be spread out over the image, and come from areas with little variation, so the light is about the same across each pixel. Debevec and Malik picked these pixels "by hand" and noted that it "could easily be automated." To automate this, we first tried a uniform grid of about 128 points, but some brightness values barely showed up. For those values the curve was mostly a guess from the smoothness term, so it wobbled. To correct this, we switched to stratified sampling. From a random pool of 200,000 pixels in the middle exposure, we take two pixels for every brightness value from 0 to 255 in each channel, about 1,500 in total, so every part of $g$ has real data. We don't check for areas with little variation, but picking at random from the whole image keeps the samples spread out.
2. `Debevec` solves for $g$ with `np.linalg.lstsq`. It's a direct translation of `gsolve.m`, the Matlab code at the end of the paper, except that we solve one curve for all three channels, with $\lambda = 100$. (explanation later)
3. `compute_hdr` builds the radiance map, with three changes of ours. Each pixel uses one weight for all three channels, values within 5 levels of 0 or 255 count as clipped, and pixels clipped in every exposure are read from the shortest one as a lower bound and marked as guessed.
4. `tone_map` makes the radiance map displayable.

The paper only shows the log of the radiance map, but our dorm scene covers a range of about 3,800:1, so our `tone_map` follows Durand and Dorsey (2002). A bilateral filter, which is a blur that doesn't cross strong edges, splits the log brightness into a base layer with the big differences, like the window against the room, and a detail layer with the texture. Only the base gets compressed, so the window fits on screen while the trees in it keep their contrast.

### Robertson, Borman and Stevenson (2003)

<!-- Anand: Robertson methods go here (how it works, your implementation, what is from the paper and what you added) -->

### Mertens, Kautz and Van Reeth (2007)

Mertens et al. skip the radiance map and "keep"/merge only the "best" parts of each exposure. Under- and overexposed areas tend to be flat and colorless, so every pixel of every exposure gets three scores:

- Contrast $C$: the absolute value of a Laplacian filter on the grayscale image, which is high on edges and texture.
- Saturation $S$: the standard deviation of R, G and B, which is low for washed-out colors.
- Well-exposedness $E$: how close each channel is to 0.5(the middle in an image with float values), using a Gaussian with $\sigma = 0.2$, multiplied across the channels.

The scores are multiplied, so a pixel $ij$ of exposure $k$ has to do well on all three at once:

$$W_{ij,k} = C_{ij,k}^{\,w_C} \times S_{ij,k}^{\,w_S} \times E_{ij,k}^{\,w_E}$$

The exponents $w_C$, $w_S$ and $w_E$ set how much each measure matters. An exponent of 0 turns a measure off, so we can prioritize some qualities over others. We use 1 for all three. The weights are then normalized to sum to 1 at each pixel, and the fused image is the weighted average of the exposures. The raw scores have no fixed scale, so without this a pixel that scores high in every exposure would come out brighter than any of them. With weights that sum to 1, each fused pixel stays between the values of the exposures, and the weights only decide how much each exposure contributes. 

Done pixel by pixel, which is our `blend_naive`, this leaves the image full of noise, because the weights can jump between neighboring pixels. **So the paper blends with pyramids** (Burt & Adelson, 1983). Each exposure becomes a Laplacian pyramid, which holds its detail at every scale, and each weight map becomes a Gaussian pyramid of blurred copies. The weighted average is taken at every level, and the levels are collapsed back into one image. At the coarse levels the weights are blurred enough that the flicker averages out, while the fine detail still comes from whichever exposure has it.

`fuse_exposures` does this with OpenCV's `pyrDown` and `pyrUp`, and picks the number of levels automatically by halving the image until the smallest level is about 16 pixels across (a value that gave good results and good run time) but this value can be modified.

### Interface and testing

There's no graphical interface. Each scene's exposures (JPEGs with their EXIF data) are in their own folder in `images/`: `funt_office`, `room1` and `room2`. We set `scene` at the top of the notebook to one of these folders and run it from top to bottom, and it saves its results as PNGs in the same folder. It sorts the exposures by exposure time, aligns them, and runs Debevec and Mertens with $\lambda$ and the three exponents as parameters, showing and saving each result and printing how long every step took.

To test the pieces, we collapsed a Laplacian pyramid without blending and got the original image back, with a maximum error around $10^{-7}$ from float32 rounding. After every speedup we compared the new output with the old one. Mertens changed by less than half a percent on average, and Debevec by at most 1 out of 255 on a handful of pixels.

## Results

### Test scenes

The office scene from the Funt HDR dataset has five exposures one stop apart (Figure 2), and less than 1% of its barred window is clipped in the shortest one. Our dorm room has three exposures two stops apart, and part of its sky is clipped even in the shortest one, so it's the harder test.

<table>
<tr>
<td><img src="figures/funt_office_1-60s.jpg" width="250" alt="Office at 1/60 s. The room is almost black, but the building outside the window is clearly visible."></td>
<td><img src="figures/funt_office_1-15s.jpg" width="250" alt="Office at 1/15 s, the normal exposure. The cabinet and desk are dark brown and the window is bright and pale."></td>
<td><img src="figures/funt_office_1-4s.jpg" width="250" alt="Office at 1/4 s. The room is well lit, but the window is blown out to white."></td>
</tr>
<tr><td align="center">1/60 s</td><td align="center">1/15 s (normal)</td><td align="center">1/4 s</td></tr>
</table>

*Figure 2. Three of the five office exposures. Each one only shows part of the scene well.*

### Debevec

<table>
<tr>
<td><img src="figures/funt_office_1-15s.jpg" width="250" alt="Office normal exposure, with a dark cabinet and desk and a pale window."></td>
<td><img src="figures/funt_office_debevec_log.jpg" width="250" alt="Log of the radiance map. Everything is visible, including the building outside, but the whole image is flat and hazy with no real blacks."></td>
<td><img src="figures/funt_office_debevec.jpg" width="250" alt="Our tone mapped Debevec result. Deep blacks, visible wood grain on the cabinet, and a strongly colored orange building outside the window."></td>
</tr>
<tr><td align="center">Normal exposure</td><td align="center">Log of the radiance map</td><td align="center">Our tone mapping</td></tr>
</table>

*Figure 3. Debevec and Malik on the office scene, displayed the way the paper does it (middle) and with our tone mapper (right).*

The log of the radiance map, which is how the paper displays it, keeps detail everywhere, but it looks flat and hazy. Our tone mapping adds real blacks and local contrast, so the building outside and the wood grain on the cabinet are clear. It also pushes too far: the building turns orange and the space under the desk stays very dark, which looks slightly unrealistic to us. That comes from our tone mapper as much as from Debevec's method, since both images come from the same radiance map.

### Mertens

<table>
<tr>
<td><img src="figures/funt_office_mertens_naive.jpg" width="250" alt="Naive Mertens blend of the office. Bright and well exposed overall, with a grainy texture over the whole image."></td>
<td><img src="figures/funt_office_mertens.jpg" width="250" alt="Pyramid Mertens blend of the office. Bright, saturated and clean, with the building still visible through the window."></td>
</tr>
<tr>
<td><img src="figures/funt_office_mertens_naive_crop.jpg" width="250" alt="Close-up of the naive blend: the yellow wall, a basket and a puzzle box are covered in colored speckles."></td>
<td><img src="figures/funt_office_mertens_crop.jpg" width="250" alt="The same close-up in the pyramid blend: the wall, basket and puzzle box are smooth and sharp."></td>
</tr>
<tr><td align="center">Naive blend</td><td align="center">Pyramid blend</td></tr>
</table>

*Figure 4. Mertens et al. on the office scene, blending pixel by pixel (left) and with pyramids (right). The bottom row is a close-up of the desk.*

The naive blend picks sensible exposures, but it's covered in salt and pepper noise. Turning the measures off one at a time showed us why. Well-exposedness alone gives a clean result, since a pixel's brightness changes smoothly across a region. Saturation brings speckles back on gray surfaces, where it's close to 0 in every exposure and mostly measures color noise, but after normalizing, 0.004 against 0.002 still means twice the weight. Contrast is the worst, since the Laplacian treats sensor noise and JPEG artifacts as real detail. **The pyramid blend keeps the same exposure choices without the noise**, and it's our brightest and most colorful result.

### Robertson

<!-- Anand: add the Robertson result figures here and expand this part -->

Robertson et al. (2003) use the same model as Debevec, but they alternate between fitting the curve and estimating the radiance until the curve stops changing. Their weights favor longer exposures, so a blown-out long exposure could outvote a good short one. Giving clipped values zero weight dropped the curve error on a synthetic test from 14% to under 5%. Our version fits one curve on 50,000 random pixels in about 3.3 s.

### The dorm room, and where fusion fails

<table>
<tr>
<td><img src="figures/room2_normal.jpg" width="250" alt="Dorm room normal exposure. The window is blown out to nearly white and the photo wall on the right is pale blue."></td>
<td><img src="figures/room2_debevec.jpg" width="250" alt="Debevec result on the dorm room. More contrast overall, the window is still pale, and the photo wall on the right is a strong blue."></td>
<td><img src="figures/room2_mertens.jpg" width="250" alt="Mertens result on the dorm room. The window shows a blue sky with clouds and detailed trees, and the room looks natural."></td>
</tr>
<tr><td align="center">Normal exposure (1/8 s)</td><td align="center">Debevec</td><td align="center">Mertens</td></tr>
</table>

<table>
<tr>
<td><img src="figures/room2_window_short.jpg" width="190" alt="Close-up of the window in the shortest exposure. The sky is a saturated blue with clouds, and the room around it is dark."></td>
<td><img src="figures/room2_window_normal.jpg" width="190" alt="Close-up of the window in the normal exposure. The sky is almost white."></td>
<td><img src="figures/room2_window_debevec.jpg" width="190" alt="Close-up of the window in the Debevec result. The sky is pale with faint clouds."></td>
<td><img src="figures/room2_window_mertens.jpg" width="190" alt="Close-up of the window in the Mertens result. The sky is light blue with visible clouds."></td>
</tr>
<tr><td align="center">Shortest (1/30 s)</td><td align="center">Normal</td><td align="center">Debevec</td><td align="center">Mertens</td></tr>
</table>

*Figure 5. Our dorm room scene. Top: the normal exposure and both results. Bottom: a close-up of the window, where part of the sky is clipped in every exposure.*

**Here Mertens gives the better image in our opinion.** The sky has some of its blue and its clouds back, the trees have more detail and the jacket more contrast, and it still looks like a photo. Debevec improves the contrast too, but its window lacks detail and the light reflecting off the photo wall turns a strong blue.

**The window is also where both methods fail.** The sky looks blue in the shortest exposure, but its blue channel is at 255 over much of it, so no exposure recorded its real color. Debevec only gets a lower bound there, and our tone mapper fades those pixels toward white instead of making up a color. Mertens reuses the clipped values as they are, which is why its sky looks bluer. Neither one is the real sky, and the fix would be one more, faster exposure. Moving objects would be another failure, since our alignment only corrects camera motion.

### Comparing the algorithms

#### Inputs

All three need aligned exposures of a still scene that together cover its whole range. Debevec and Robertson also need every exposure time, and they assume things camera JPEGs don't really meet: that a pixel value depends only on the light at that pixel in that channel, which sharpening and color processing break, and that every pixel is well exposed in at least one photo. Mertens only needs the images.

#### Process and time

After we optimized both, Debevec and Mertens took about the same time on our dorm photos (6.1 s and 6.2 s, a gap well within how much our run times varied), but for different reasons. Debevec solves its curve from about 1,500 samples, so that step costs the same at any resolution, and about 70% of its time goes into building and tone mapping the radiance map. Mertens scores and blends every pixel of every exposure, so its time grows with the resolution and the number of exposures.

#### Output

Debevec and Robertson give a radiance map proportional to the real light, which the Debevec paper uses to light computer-generated objects and to measure light. It's also very tunable, so a better tone mapper than ours could get a better image out of it. Mertens gives a good picture directly with very little tweaking, but it has no connection to the real light. And unlike editing a single photo, all three can recover detail where the normal exposure clipped, since the other exposures recorded it.

### What our changes improved

| Change | Before | After |
|---|---|---|
| One response curve for R, G and B (Debevec) | A gray house came out about 27% too green | Gray stays gray |
| Lower bound for pixels clipped everywhere (Debevec) | The sky came out yellow/green | No more yellow/green sky |
| One weight per pixel for all channels (Debevec) | Colored speckles on the window bars | Clean bars |
| Local tone mapping (Debevec) | Bright windows became a white glow | The office window keeps its detail |
| Speedups (Mertens / Debevec) | About 37 s / about 12 s | About 6 s each |
| Zero weight for clipped values (Robertson) | 14% curve error on a synthetic test | Under 5% |

## Accessibility

Our results are almost entirely visual, which raises two problems we think are worth fixing.

The first is that color carries a lot of the meaning. A viewer with a color vision deficiency could miss problems like the yellow/green sky or the lime green house, and the same goes for plots where the red, green and blue curves only differ by color. Plots should also use line styles and labels, and maps of a single value, like the weight maps, should stay in grayscale, as `display_weights` already does, or use a colormap designed for color vision deficiencies like cividis (Nuñez et al., 2018). Color problems can also be given as numbers, which is how we caught the green house: it measured about 27% too green.

The second is that we judge quality only by eye, so a blind or low-vision reader can't check our claim that Mertens looks better. We would put numbers next to every result, like its mean contrast, saturation and well-exposedness and its percentage of clipped pixels. Mertens is built to maximize its own three measures, so for a fair score we would add a standard fusion metric like MEF-SSIM (Ma et al., 2015). For this report, **we added alt text to every figure** so a screen reader can describe it.

## Ethical implications

A fused, tone mapped photo looks like a single shot, but it combines several moments, processes every area differently and carries our tone mapper's taste in brightness and contrast. Someone could reasonably think that's what the place looks like in person, like a real estate listing that shows a room brighter and more evenly lit than it really is. Amateur photographers might also compare their own photos with fused ones and think their camera is the problem. As with photo editing in general, **the answer is to say how the image was made**.

For images used as evidence or data, the stakes are higher. Cromey (2010) asks that scientific images keep their original data, and treats changes applied to only one area of an image as questionable, which is exactly what fusion does on purpose. So a fused image should only be used as data if that's disclosed and the original exposures are kept. Our code already tracks the pixels that were clipped in every exposure and fades them toward white instead of inventing a color, and that mask could be shown to the viewer.

On the other hand, fusion can bring a photo closer to what a person actually saw. Our eyes adapt as we look around, so in the dorm room we can see both the trees outside and the jacket on the bed, while a single exposure can only record one of them well. So increasing the dynamic range, the way Debevec's method does, can make an image look more natural than any single exposure.

## Schedule

| Proposal plan (October) | What actually happened |
|---|---|
| Capture bracketed photos, about a day (Sebastian) | Took much longer. We reshot three photo sets to capture the window |
| Align and resize the exposures (Anand) | ECC alignment worked early |
| Define our own "best" pixel from exposure, contrast and detail (Sebastian) | Replaced by implementing and comparing existing papers |
| Write the blending code together, expected to take the longest | Debevec took the longest, with 8 rounds of fixes. Then came Mertens, the speedups and Robertson |
| Stretch goals: ghost removal, handheld alignment, flash/no-flash, focus stacking | Moved to future work, except for a handheld option in the alignment code |

**The biggest change was the goal.** After reading the papers, it made more sense to understand their rules and where they break than to invent our own from scratch. The other change was the timing. The proposal had no dates, so it was hard to tell when we were falling behind, and we didn't expect how long it takes to get one paper working on real camera JPEGs. If we did it again, we would set a date for each milestone and get one full pipeline running on our own photos early, since that's where most of the surprises were.

## Issues

Most of what went wrong came from the same place: **the papers assume clean measurements, and our photos are camera JPEGs that have been clipped, sharpened and color processed**.

### Taking the photos

We reshot three photo sets because the window wasn't captured well enough. In one set, two exposures were only a third of a stop apart, which left Debevec almost no data for the bright end of its curve.

### Pixels clipped in every exposure

Our first full Debevec run gave a yellow/green sky. The sky was clipped in every photo, so it had no usable measurement, and our first patch copied the nearest valid pixel, which was the dark window frame. Reading those pixels from the shortest exposure as a lower bound fixed it. JPEG compression also scatters blown-out areas across values like 250 to 254, which the hat weight still trusts, so we now treat anything within 5 levels of 0 or 255 as clipped.

### Treating the color channels separately

Solving a separate curve per channel, like the paper does, turned white highlights blue where red's curve flattened out at the top. With the badly spaced set, it turned a neutral gray house about 27% too green where green's curve drifted. Camera JPEGs are already white balanced, so one shared curve fits them, and it gets three times the data. We also moved to stratified sampling, since our first uniform grid left some brightness levels almost empty, and raised $\lambda$ from 10 to 100 to stop the curve from wobbling. Weighting each channel separately caused colored speckles on the window bars, since at sharp edges each channel came from a different exposure, so now all three use the weight of the worst one.

### Tone mapping

The paper doesn't cover tone mapping, and it took us more attempts than anything else. Our first version came out dark and washed out, since the bright window set its scale and it compressed each channel separately. Reinhard's global operator kept the colors right but never reached a real black, so we added a black point and an S-curve. Because it's global, it also turned bright windows into a white glow, which is why we moved to Durand and Dorsey's local method. Clipping each channel at 1 then turned the window mint, so now we scale the whole pixel down instead.

### Slow pipelines

At first Mertens took about 37 s and Debevec about 12 s. Profiling showed that the time went into library calls on full-resolution images, not into our loops. For example, scikit-image's `resize` also interpolated along the color axis, in float64. Switching to OpenCV's pyramids, float32 and lookup tables brought Mertens down to about 6 s. If we had only optimized Mertens, though, comparing the times would mostly show which pipeline we worked harder on, so we did the same for Debevec, which now also takes about 6 s.

These issues are why Debevec took the longest, why Robertson came last and why the stretch goals moved to future work. They also shifted the project, since a lot of the work became figuring out what each paper assumes and what to do when real photos break it.

## Future work

Since these papers, phones have moved to burst merging (Hasinoff et al., 2016), which aligns and merges many short frames in raw format, before any JPEG processing. Deep learning methods help most with extreme exposures and moving objects (Kalantari & Ramamoorthi, 2017), and some even recover an HDR image from a single photo (Liu et al., 2020). Newer doesn't automatically mean better, though, since the MEFB benchmark (Zhang, 2021) found that classic methods like Mertens stay competitive.

With more time, we would compare our implementations with these methods on the same scenes. A burst merge of the dorm room would show how much of our trouble came from using JPEGs, and a deep learning method could be tested on the clipped sky, where it might fill in a convincing sky the camera never recorded. We would score every result with MEFB's metrics, like MEF-SSIM (Ma et al., 2015), to take some of the ambiguity out of calling one image "better." We would also try ghost-aware fusion, which takes each moving object from a single exposure instead of blending blurry copies of it.

## References

Burt, P. J., & Adelson, E. H. (1983). The Laplacian pyramid as a compact image code. *IEEE Transactions on Communications, 31*(4), 532–540.

Cromey, D. W. (2010). Avoiding twisted pixels: Ethical guidelines for the appropriate use and manipulation of scientific digital images. *Science and Engineering Ethics, 16*(4), 639–667.

Debevec, P. E., & Malik, J. (1997). Recovering high dynamic range radiance maps from photographs. In *Proceedings of the 24th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '97)* (pp. 369–378). https://doi.org/10.1145/258734.258884

Durand, F., & Dorsey, J. (2002). Fast bilateral filtering for the display of high-dynamic-range images. *ACM Transactions on Graphics, 21*(3), 257–266.

Evangelidis, G. D., & Psarakis, E. Z. (2008). Parametric image alignment using enhanced correlation coefficient maximization. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 30*(10), 1858–1865.

Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM, 24*(6), 381–395.

Funt, B., & Shi, L. (2010a). The rehabilitation of MaxRGB. In *Proceedings of the IS&T Eighteenth Color Imaging Conference*. San Antonio, TX.

Funt, B., & Shi, L. (2010b). The effect of exposure on MaxRGB color constancy. In *Proceedings of SPIE 7527, Human Vision and Electronic Imaging XV*.

Hasinoff, S. W., Sharlet, D., Geiss, R., Adams, A., Barron, J. T., Kainz, F., Chen, J., & Levoy, M. (2016). Burst photography for high dynamic range and low-light imaging on mobile cameras. *ACM Transactions on Graphics, 35*(6), Article 192.

Kalantari, N. K., & Ramamoorthi, R. (2017). Deep high dynamic range imaging of dynamic scenes. *ACM Transactions on Graphics, 36*(4), Article 144.

Liu, Y.-L., Lai, W.-S., Chen, Y.-S., Kao, Y.-L., Yang, M.-H., Chuang, Y.-Y., & Huang, J.-B. (2020). Single-image HDR reconstruction by learning to reverse the camera pipeline. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 1651–1660).

Ma, K., Zeng, K., & Wang, Z. (2015). Perceptual quality assessment for multi-exposure image fusion. *IEEE Transactions on Image Processing, 24*(11), 3345–3356.

Mertens, T., Kautz, J., & Van Reeth, F. (2007). Exposure fusion. In *Proceedings of the 15th Pacific Conference on Computer Graphics and Applications (Pacific Graphics 2007)* (pp. 382–390). https://doi.org/10.1109/PG.2007.17

Nuñez, J. R., Anderton, C. R., & Renslow, R. S. (2018). Optimizing colormaps with consideration for color vision deficiency to enable accurate interpretation of scientific data. *PLOS ONE, 13*(7), e0199239.

Reinhard, E., Stark, M., Shirley, P., & Ferwerda, J. (2002). Photographic tone reproduction for digital images. *ACM Transactions on Graphics, 21*(3), 267–276.

Robertson, M. A., Borman, S., & Stevenson, R. L. (2003). Estimation-theoretic approach to dynamic range enhancement using multiple exposures. *Journal of Electronic Imaging, 12*(2), 219–228.

Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. In *Proceedings of the 2011 International Conference on Computer Vision (ICCV)* (pp. 2564–2571).

Zhang, X. (2021). Benchmarking and comparing multi-exposure image fusion algorithms. *Information Fusion, 74*, 111–131.

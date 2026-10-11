# PHANTOM mathematical appendix — working derivations

This is a living appendix. Equations and implementation notes must be checked against the actual data product and experiment before they are presented as validated results.

## A. Monostatic radar equation and sigma-nought calibration

For a radar transmitting power \(P_t\) with transmit and receive antenna gains \(G_t,G_r\), wavelength \(\lambda\), target radar cross-section \(\sigma\), range \(R_t\) on transmit and \(R_r\) on receive, the free-space radar equation is

\[
P_r = \frac{P_t G_t G_r \lambda^2 \sigma}{(4\pi)^3 R_t^2 R_r^2 L},
\]

where \(L\) groups system and propagation losses. In a monostatic geometry \(R_t=R_r=R\), so received power decays as \(R^{-4}\):

\[
P_r = \frac{P_t G_t G_r \lambda^2 \sigma}{(4\pi)^3 R^4 L}.
\]

A distributed ocean surface is not a point target. Its return is normalised by illuminated area and geometry to form a dimensionless backscatter coefficient. For Sentinel-1 Level-1 products, calibration uses product-provided calibration lookup tables. In the common product notation, the calibrated coefficient is obtained from detected digital power and the relevant calibration LUT, e.g. \(\sigma^0 = |DN|^2/A_\sigma^2\), with the exact interpretation and processing dependent on product type/version and annotation definitions. Do not infer the LUT from display pixel values.

The three frequently encountered conventions are:

- \(\beta^0\): normalised to unit area in slant-range geometry.
- \(\sigma^0\): normalised to unit ground area.
- \(\gamma^0\): terrain/reference-plane normalisation used in particular processing conventions.

For a flat surface with incidence angle \(\theta\), \(\sigma^0 = \beta^0\sin\theta\); a common ellipsoid/reference-plane relation is \(\gamma^0=\sigma^0/\cos\theta\). These relations are not substitutes for product-specific calibration and terrain-correction documentation. The implementation should read the official LUT/metadata or use a validated processor, then record whether values are linear power or dB. Never apply the logarithm before calculations that assume linear intensity.

## B. Azimuth resolution and moving-target displacement

For an antenna of physical along-track length \(L_a\), the approximate real-aperture azimuth beamwidth is \(\theta_a\approx\lambda/L_a\). At slant range \(R\), the illuminated along-track footprint is about \(R\lambda/L_a\), so the platform moving at speed \(V\) synthesises an aperture of duration \(T_s\approx R\lambda/(L_a V)\).

The azimuth Doppler rate for a simple broadside geometry is approximately

\[
|K_a|\approx\frac{2V^2}{\lambda R}.
\]

The Doppler bandwidth accumulated over the synthetic aperture is therefore

\[
B_D\approx |K_a|T_s\approx\frac{2V}{L_a}.
\]

Using the time-bandwidth resolution relation \(\rho_a\approx V/B_D\) gives

\[
\boxed{\rho_a\approx L_a/2},
\]

which is approximately independent of slant range in this idealised stripmap derivation. Real products are also affected by processing, antenna pattern, sampling, apodisation, multilooking and mode-specific geometry.

For a moving point target with radial velocity component \(v_r\), the monostatic Doppler shift is \(f_D=2v_r/\lambda\). A stationary-scene processor maps a Doppler-centroid difference to an approximate along-track image displacement

\[
\Delta x\approx-\frac{\lambda R}{2V}f_D\approx-\frac{R}{V}v_r.
\]

The sign depends on the velocity and image-axis convention. This is a first-order explanation, not a universal correction: orbit geometry, squint, target heading, radial-velocity projection and the processor's Doppler model must be taken into account. AIS comparisons should report timing and geolocation uncertainty before applying a correction.

## C. Single-look, multilook Gamma and compound-Gaussian K clutter

Under fully developed speckle, a complex return can be modelled as circular complex Gaussian. Its intensity \(Z=|S|^2\) is exponential:

\[
f(z\mid\mu)=\frac{1}{\mu}e^{-z/\mu},\qquad z\ge0.
\]

If \(L\) independent looks are averaged, mean intensity \(\mu\) is preserved and the intensity follows a Gamma distribution with shape \(L\) and scale \(\mu/L\):

\[
f(z\mid L,\mu)=\frac{L^L}{\Gamma(L)\mu^L}z^{L-1}e^{-Lz/\mu}.
\]

For arbitrary Gamma shape \(k\) and scale \(\theta\), the log-likelihood for independent samples \(z_1,\ldots,z_n\) is

\[
\ell(k,\theta)=(k-1)\sum_i\log z_i-\frac{1}{\theta}\sum_i z_i-nk\log\theta-n\log\Gamma(k).
\]

The Weibull intensity model has density \(f(z)=\frac{k}{\lambda}(z/\lambda)^{k-1}\exp[-(z/\lambda)^k]\). Gamma, Weibull and K models should be fitted by MLE, then compared using \(AIC=2p-2\ell(\hat\theta)\) and QQ/PP plots. AIC requires the same sample observations and likelihood conventions for valid comparison; neighbouring SAR pixels are spatially dependent, so the nominal sample size exaggerates independent information.

For a compound-Gaussian K model, let speckle \(X\sim\operatorname{Exponential}(\text{mean}=1)\) and texture \(Y\sim\operatorname{Gamma}(\nu,\text{scale}=\mu/\nu)\) be independent; let \(Z=XY\). Conditioning on \(Y=y\) gives \(f(z\mid y)=y^{-1}e^{-z/y}\). Integrating over the Gamma texture using the modified Bessel function \(K_{\nu-1}\) gives

\[
f_K(z\mid\nu,\mu)=\frac{2}{\Gamma(\nu)}\left(\frac{\nu}{\mu}\right)^{(\nu+1)/2}z^{(\nu-1)/2}K_{\nu-1}\left(2\sqrt{\frac{\nu z}{\mu}}\right),\quad z>0.
\]

The K implementation in `phantom.statistics.clutter` maximises this likelihood on log-parameters, using an exponentially scaled Bessel function for numerical stability. It needs checking on real, homogeneous ocean patches and needs spatially separated train/test patches to avoid treating correlated pixels as independent replications.

## D. CA-CFAR threshold under exponential clutter

Let the cell under test \(Z_0\sim\operatorname{Exp}(\mu)\) and \(N\) independent reference cells \(Z_i\sim\operatorname{Exp}(\mu)\). Define the training mean \(\bar Z=N^{-1}\sum_i Z_i\), and declare a detection when \(Z_0>\alpha\bar Z\). Conditional on the training mean,

\[
\Pr(Z_0>\alpha\bar Z\mid\bar Z)=e^{-\alpha\bar Z/\mu}.
\]

Since \(N\bar Z/\mu\) is Gamma with shape \(N\) and unit scale, its Laplace transform gives

\[
P_{FA}=\mathbb E[e^{-\alpha\bar Z/\mu}]=(1+\alpha/N)^{-N}.
\]

Solving for the multiplier yields

\[
\boxed{\alpha=N(P_{FA}^{-1/N}-1)}.
\]

This implemented baseline assumes IID exponential intensity. Multilook Gamma data, correlated reference cells, clutter edges, target contamination and CFAR loss change the achieved false-alarm rate. The mandatory validation is empirical: simulate under the null, calculate the observed false-alarm proportion and its binomial confidence interval, then repeat on homogeneous real ocean patches. For Gamma/K clutter, estimate a distribution-specific threshold from the fitted tail rather than reusing the exponential formula without justification.

## E. Gaussian Wasserstein loss for rotated boxes

Represent an oriented box \(b=(c_x,c_y,w,h,\phi)\) by a Gaussian with mean \(m=(c_x,c_y)^T\) and covariance

\[
\Sigma=R(\phi)\begin{bmatrix}w^2/12&0\\0&h^2/12\end{bmatrix}R(\phi)^T,
\quad R(\phi)=\begin{bmatrix}\cos\phi&-\sin\phi\\\sin\phi&\cos\phi\end{bmatrix}.
\]

The squared 2-Wasserstein distance between Gaussian distributions is

\[
W_2^2=\|m_1-m_2\|^2+\operatorname{tr}\left(\Sigma_1+\Sigma_2-2(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2})^{1/2}\right).
\]

For positive-semidefinite 2-by-2 matrices, the trace of the matrix square root can be evaluated in closed form:

\[
\operatorname{tr}\left((\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2})^{1/2}\right)=\sqrt{\operatorname{tr}(\Sigma_1\Sigma_2)+2\sqrt{\det\Sigma_1\det\Sigma_2}}.
\]

`phantom.detection.gwd_loss.GaussianWassersteinBoxLoss` uses this expression, with the trace product expressed using the angle difference. Unit tests check identity, symmetry, positivity and finite gradients. Before claiming detector improvement, train against the same data/split and compute matched metrics; a correct loss implementation is not itself evidence of improved detection.

## F. Kalman predict/update equations and Mahalanobis gating

For state \(x_k=[e,n,v_e,v_n]^T\) and a constant-velocity time step \(\Delta t\),

\[
F=\begin{bmatrix}1&0&\Delta t&0\\0&1&0&\Delta t\\0&0&1&0\\0&0&0&1\end{bmatrix},\quad x^-_k=Fx_{k-1},\quad P^-_k=FP_{k-1}F^T+Q.
\]

For position measurement \(z_k=Hx_k+\epsilon\), where \(H=\begin{bmatrix}1&0&0&0\\0&1&0&0\end{bmatrix}\) and measurement covariance is \(R\),

\[
\nu=z-Hx^-,\quad S=HP^-H^T+R,\quad K=P^-H^TS^{-1},
\]
\[
x=x^-+K\nu,\quad P=(I-KH)P^-(I-KH)^T+KRK^T.
\]

The code uses the Joseph covariance update form to help retain numerical symmetry/positive-semidefiniteness. The squared innovation Mahalanobis distance is

\[
d^2=\nu^TS^{-1}\nu.
\]

Under a correctly specified Gaussian two-dimensional innovation, a \(p\)-probability gate keeps candidates where \(d^2\le\chi^2_{2,p}\). A gate is a candidate filter, not an association posterior; clutter likelihood, track existence, timing and global assignment still matter.

## G. Split-conformal finite-sample coverage

Given calibration nonconformity scores \(s_1,\ldots,s_n\) exchangeable with a future score, sort the scores and choose the index

\[
k=\lceil(n+1)(1-\alpha)\rceil.
\]

Set \(q=s_{(k)}\), using \(q=\infty\) if \(k>n\). A regression interval is \([\hat y-q\hat\sigma,\hat y+q\hat\sigma]\), where \(\hat\sigma>0\) is a fixed or separately estimated scale and calibration scores use the same normalisation. Under exchangeability this construction provides marginal finite-sample coverage of at least \(1-\alpha\). It does not promise conditional coverage in every region or sea state, and the guarantee can degrade under domain shift, temporal dependence or scene leakage. Calibration/test splitting must therefore be done by scene or other appropriate independent unit.

## H. Benjamini–Hochberg false-discovery control

Given valid null p-values \(p_1,\ldots,p_m\), sort them as \(p_{(1)}\le\cdots\le p_{(m)}\). For target FDR \(q\), find

\[
k=\max\left\{i:p_{(i)}\le\frac{i}{m}q\right\}
\]

and reject the hypotheses corresponding to \(p_{(1)},\ldots,p_{(k)}\). The step-up method controls the expected false-discovery proportion under independence and suitable positive-dependence assumptions. Raw neural-network scores are not null p-values. For PHANTOM, p-values need a calibrated null model for clutter/false detections, and dependence due to overlapping tiles or scene-wide effects must be assessed before asserting a formal guarantee.

## I. OS-CFAR threshold and fitted K-CFAR threshold

For OS-CFAR let the training cells be independent exponential variables with unit mean, and let \(X_{(k)}\) be their \(k\)-th smallest order statistic among \(N\) cells. Declare a detection when the independent cell under test \(Z_0\) exceeds \(\alpha X_{(k)}\). Its false-alarm probability is

\[
P_{FA}=\mathbb E[\exp(-\alpha X_{(k)})].
\]

The exponential order statistic has the distributional representation \(X_{(k)}=\sum_{j=N-k+1}^{N} E_j/j\), with independent unit-mean exponential \(E_j\). Therefore its Laplace transform is

\[
P_{FA}=\prod_{j=N-k+1}^{N}\frac{j}{j+\alpha}.
\]

The multiplier is found by solving this monotonic equation for \(\alpha\). The rank convention must be specified: here \(k=1\) is the smallest sample. For compound-Gaussian K intensity \(Z=XY\), where \(X\sim\mathrm{Exp}(1)\) and \(Y\sim\mathrm{Gamma}(\nu,1/\nu)\), estimate the distribution of the ratio of a fresh CUT draw to a chosen reference statistic (mean or order statistic) under the fitted \(\nu\). The \((1-P_{FA})\) quantile of that ratio gives a Monte Carlo threshold multiplier. Its standard error/uncertainty depends on simulation count; save seed, count, rank/reference definition and empirical validation. This K threshold is not the exponential CA threshold.

## J. Spatial Poisson process for unmatched-detection anomalies

For a spatial region \(A\) and intensity function \(\lambda(s)\) in detections per unit area, a Poisson point process has likelihood for observed locations \(s_1,\ldots,s_n\)

\[
L(\lambda)=\exp\left[-\int_A\lambda(s)\,ds\right]\prod_{i=1}^{n}\lambda(s_i),\qquad
\ell=\sum_{i=1}^{n}\log\lambda(s_i)-\int_A\lambda(s)\,ds.
\]

For cells \(A_i\) with counts \(N_i\) and approximately constant intensity \(\lambda_i\), the log likelihood is

\[
\ell=\sum_i\left[N_i\log(\lambda_i |A_i|)-\lambda_i|A_i|-\log(N_i!)\right].
\]

For a predeclared cell under a homogeneous null, \(N_i\sim\mathrm{Poisson}(\lambda_0|A_i|)\), and an upper-tail p-value is \(P(N\ge n_i)=\mathrm{sf}(n_i-1;\lambda_0|A_i|)\). If the background varies by region, environment, sensor coverage or vessel traffic, estimate an inhomogeneous null rather than using one global rate. Correct the multiple testing over cells and account for estimating \(\lambda\) from data.

## K. Aleatoric/epistemic predictive variance decomposition

Let model/member \(m\) predict conditional mean \(\mu_m(x)\) and aleatoric variance \(\sigma^2_m(x)\). The law of total variance gives

\[
\mathrm{Var}(Y\mid x)=\underbrace{\mathbb E_m[\sigma_m^2(x)]}_{\text{aleatoric}}+\underbrace{\mathrm{Var}_m[\mu_m(x)]}_{\text{epistemic}}.
\]

Estimate the first term by the mean predicted conditional variance and the second by the across-member variance of predicted means. For classification, predictive entropy minus expected member entropy is a common epistemic-information diagnostic (mutual information). These are model-based decompositions, so validate whether each quantity predicts the relevant type of error on held-out scenes.

## L. Temperature scaling and expected calibration error

For class logits \(z_i\), temperature scaling uses \(p_i(T)=\mathrm{softmax}(z_i/T)\). Estimate a single \(T>0\) by minimising held-out negative log-likelihood. For confidence bins \(B_b\), top-label ECE is

\[
\mathrm{ECE}=\sum_b\frac{|B_b|}{n}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|.
\]

ECE depends on bin choices and does not guarantee calibration in every subgroup. Report Brier score, NLL and reliability diagrams as complementary summaries; never fit \(T\) on the final test set.

## M. Astronomical dirty beam and CLEAN-style recovery

A sampled radio-interferometer Fourier plane \(S(u,v)\) multiplies the Fourier transform of the sky brightness \(I(l,m)\). Inverse Fourier transform yields a dirty image, which equals the true sky convolved with the dirty beam/PSF under the usual imaging model. Missing uv samples produce structured sidelobes. A simplified Högbom CLEAN iteration finds the largest residual peak, adds a fraction \(g\) of that peak to a component image and subtracts the shifted PSF times that amplitude from the residual:

\[
C_{t+1}(x)=C_t(x)+g a_t\delta(x-x_t),\qquad R_{t+1}(x)=R_t(x)-g a_t B(x-x_t).
\]

SAR focusing also applies coherent matched filtering/aperture synthesis and produces a point-spread response, but its acquisition geometry, range-Doppler processing, moving-target effects and noise/clutter statistics differ from radio interferometry. PHANTOM's simulation compares the response shapes and sidelobe/residual behaviour as a signal-processing analogy, not as an interchangeable processing algorithm.

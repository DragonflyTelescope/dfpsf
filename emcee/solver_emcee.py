"""
Code to solve the PSF matching problem using emcee

"""
from astropy.convolution import convolve as convolve2
import emcee
import numpy as np

def custom_sampling(psf1, psf2, noise1, noise2, nsamples=1000):
    ndim, nwalkers = 10, 200

    #     scale, offset, dx, dy, sigma1, q1, pa1, sigma2, q2, pa2
    initial_pos = [1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0, 1, 1, 0.0]
    pos = [initial_pos + 1e-2*np.random.randn(ndim) for i in range(nwalkers)]
    sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob, \
                                        args=(psf1,psf2,noise1,noise2))
    print("   .. running MCMC")
    sampler.run_mcmc(pos, nsamples, rstate0=np.random.get_state())
    burnin = nsamples - 100
    if (nsamples > 400):
        burnin = nsamples - 200
    samples = sampler.chain[:, burnin:, :].reshape((-1, ndim))
    return samples


def lnprior(theta):
    s,o,dx,dy,sig1,q1,pa1,sig2,q2,pa2 = theta

    if 0.01 < s < 10 and -100 < o < 100 and dx < 2.5 and dy < 2.5 \
            and  0.01 < sig1 < 2.0 \
            and  0.01 < q1 < 1.0 and 0.0<pa1<180.0 \
            and  0.01 < sig2< 2.0 and 0.01<q2 < 1.0 and 0.0<pa2<180.0:
        return (-1000*sig1/np.sqrt(q1)*sig2/np.sqrt(q2))
    return -np.inf



def mkmodel(im,s,o,dx,dy,sig,q,pa):

    kernel = twodgauss(dx,dy,sig,q,pa,7)
    model = s*convolve2(im,kernel, normalize_kernel=False) + o

    return model


def lnlike(theta,im1,im2,noise1,noise2):

    s,o,dx,dy,sig1,q1,pa1,sig2,q2,pa2 = theta

    model1 = mkmodel(im1,1.0,0,0,0,sig1,q1,pa1)
    model2 = mkmodel(im2,s,o,dx,dy,sig2,q2,pa2)

    residual = model1 - model2
    if np.any(np.isnan(residual)):
        return -np.inf  # Return a very low log-likelihood if NaN is detected

    inv_sigma2 = 1.0/(noise1**2 + noise2**2)
    return -0.5*(np.sum((residual)**2*inv_sigma2 - np.log(inv_sigma2)))

def lnprob(theta,im1,im2,noise1,noise2):
    lp = lnprior(theta)
    if not np.isfinite(lp):
        return -np.inf
    if np.isnan(lp + lnlike(theta,im1,im2,noise1,noise2)):
        return -np.inf
    return lp + lnlike(theta,im1,im2,noise1,noise2)


def twodgauss(dx,dy,sig,q,pa,cen):


    x = np.arange(1,cen*2,1,float)
    y = x[:,np.newaxis]

    x0 = cen + dx
    y0 = cen + dy

    sigx = sig / np.sqrt(q)
    sigy = sig * np.sqrt(q)

    pa_rad = pa/180.*np.pi
    a = np.cos(pa_rad)**2/sigx**2 + np.sin(pa_rad)**2/sigy**2
    b = 2*(1/sigx**2 - 1/sigy**2) * np.sin(pa_rad) * np.cos(pa_rad)
    c = np.sin(pa_rad)**2/sigx**2 + np.cos(pa_rad)**2/sigy**2

    z = a*(x-x0)**2 + b*(x-x0)*(y-y0) + c*(y-y0)**2
    g = np.exp(-0.5*z)

    # Check for any NaN or Inf values in the result
    if np.any(np.isnan(g)) or np.any(np.isinf(g)):
        print("NaN or Inf values detected in the Gaussian.")
        g = np.nan_to_num(g)  # Replace with zeros or small values if necessary

    g = g / np.sum(g)

    return g
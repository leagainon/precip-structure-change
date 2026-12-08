import numpy as np
from scipy import optimize


# =========== funcitons for MLE fit on log-scaled, binned data =========================
def log_interval_proba(distribution, a, b, params):
    """Compute the probability log(P(a <= x < b)) = log(F(b)-F(a))
    with improved accuracy when F(b) and F(a) are both very small
    which might be the case since the precip distrib tail decreases very fast.
    """
    # logsf(x) = log(1-F(x)) (numerically efficient)
    la, lb = distribution.logsf(a, *params), distribution.logsf(b, *params)
    # log of the bin probability:
    # P(a <= x < b) = F(b)-F(a) = 1-F(a) - (1-F(b))
    # and if we rename 1 - F(x) as S(x) (keep in mind that we have la= log(S(a)))
    # then:
    # P(...) = S(a) -S(b) = S(a)*(1-S(b)/S(a))
    # and thus:
    # log(P) = log(S(a)-S(b))
    #        = log (S(a))+log(1-S(b)/S(a))
    #        = la        +log(1- exp( log(S(a)) - log(S(b)) ) )
    #        = la        +log(1- exp( la - lb))
    bin_proba = la + np.log1p(
        -np.exp(lb - la)
    )  # log1p computes log(1+z) very accurately when z is small
    return bin_proba


def fit_censored(n_tips, distribution, step):
    """Interval censored, zero-truncated MLE fitting of the given distribution
    for the gauge tips counts n>=1 assuming that the gauges floor the true P amounts
    (e.g. step=0.1 means that P=0.19 is measured as only 1 tip)."""

    # 1. first we extract all positive numbers of tips and remove duplicates
    #    to have the full range of value taken by the data.
    n, c = np.unique(n_tips[n_tips > 0], return_counts=True)

    # 2. We define the left and right edges of the classes of our log histogram
    #    a and b are thus all the left and right edges for each class. they have the same shape.
    a = n * step
    b = (n + 1) * step

    # 3. We define the starting values for the optimization
    #    with a naive ordinary fit on the interval midpoints
    p0 = distribution.fit(
        (n_tips[n_tips > 0] + 0.5) * step, floc=0
    )  # floc=0 means the support should start at 0
    shape0, scale0 = p0[0], p0[-1]

    # 4. Now we can define the negative loglikelihood function to optimize
    def nll(theta):
        """ " theta are the parameters given in arguments
        to put in the distribution that we want to fit.
        this function computes the loglikelihood under theta"""
        # in our distributions the shape and scale parameters must remian positive
        # so we actually tranform them to np.exp(params) and then back to np.log(params)
        # in order to avoid the optimization to produce negative optimum parameters.
        # (safer than putting hard boundaries)
        shape, scale = np.exp(theta)

        # params passed to the distributions must be of the form (shape,loc,scale) and we force loc to be zero
        # since the tip number must start at 0 and not in between 0 and 1 for instance.
        params = (shape, 0, scale)

        # now the log likelohood can be computed on the log_intervals
        # ll(interval a to b) = log(F(b|theta)-F(a|theta)) - log(1-F(step|theta))
        # and we do this computation  on the full a and b vectors to have ll for all classes
        ll = log_interval_proba(distribution, a, b, params)

        # and we need to **condition** this loglikelihood on positive intervals (P>=step, eq. n>=1):
        # we want to compute:
        # ll(a-b) = log(P(a<=x<b | x>= step))
        #         = log(P(a<= x <b)/P(x>= step))
        #         = log(P(a<= x <b)/(1-P(x<step)))
        #         = log(P(a<= x <b))-log(1-P(x<step))
        #         = ll - logsf(step)
        ll -= distribution.logsf(step, *params)

        # Finally, we compute the total negative log loglikelihood:
        # writing P(n)=P(n<=X<=n+1)=ll(n) = ll of the values being in the n^th class,
        # Assuming independence (which actually does not really stand in our case....),
        # we can write the joint proba of observing our data as:
        # L(theta)=P(n_1|theta)*P(n_2|theta)-...*P(n_N|theta)=Product(P(n_i|theta))
        # where each factor is a bin proba (and not a density since we work we binned values).
        # And since each time a certain number of tip is recorded it adds the same factor P,
        # we need to add c_n as exponent for each term:
        # -ll_tot = -log(product(P(n)^c_n))=
        #         = -sum(c_n * ll(n) )
        return -(c * ll).sum()

    res = optimize.minimize(
        nll,
        np.log([shape0, scale0]),  # back-transform the parameters
        method="Nelder-Mead",
        options={"fatol": 1e-8, "maxiter": 5000},
    )
    shape, scale = np.exp(res.x)
    return {
        "shape": shape,
        "scale": scale,
        "nll": res.fun,
        "aic": 2 * res.fun + 2 * 2,
        "success": res.success,
        "n": n,
        "counts": c,
    }


def expected_counts(fit, d, step=0.1):
    """Given a fitted distribution, computes the expected number of observations
    that shoudl have fallen in each bin of the fit data"""
    params = (fit["shape"], 0, fit["scale"])
    a, b = fit["n"] * step, (fit["n"] + 1) * step
    p = np.exp(log_interval_proba(d, a, b, params) - d.logsf(step, *params))
    return fit["counts"].sum() * p

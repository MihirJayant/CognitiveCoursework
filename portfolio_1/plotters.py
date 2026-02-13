# -*- coding: utf-8 -*-
"""
Functions for plotting distributions and performance metrics.

Used to visualise ideal observer model outputs and performance on the 
"ventriloquist effect" illustration project.

First released on Thu Nov 22 2023

@author: Joao Filipe Ferreira
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker

def gaussian(x, mu, sigma):
    """
    Generate a Gaussian distribution centred in mu and with standard deviation sigma.

    Parameters
    ----------
    mu, sigma
        mean and standard deviation of Gaussian distribution.
    """
    return 1 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-(x - mu)**2 / (2 * sigma**2))

def find_nearest_idx(vector, value):
    """
    Finds index of element nearest to input value in a vector.

    Parameters
    ----------
    mu, sigma
        mean and standard deviation of Gaussian distribution.
    """    
    array = np.asarray(vector)
    idx = (np.abs(vector - value)).argmin()
    return idx

def heatmap(data, row_labels, col_labels, ax=None,
            cbar_kw=None, cbarlabel="", **kwargs):
    """
    Create a heatmap from a numpy array and two lists of labels.

    Parameters
    ----------
    data
        A 2D numpy array of shape (M, N).
    row_labels
        A list or array of length M with the labels for the rows.
    col_labels
        A list or array of length N with the labels for the columns.
    ax
        A `matplotlib.axes.Axes` instance to which the heatmap is plotted.  If
        not provided, use current axes or create a new one.  Optional.
    cbar_kw
        A dictionary with arguments to `matplotlib.Figure.colorbar`.  Optional.
    cbarlabel
        The label for the colorbar.  Optional.
    **kwargs
        All other arguments are forwarded to `imshow`.
    """

    if ax is None:
        ax = plt.gca()

    if cbar_kw is None:
        cbar_kw = {}

    im = ax.imshow(data, **kwargs)

    cbar = ax.figure.colorbar(im, ax=ax, **cbar_kw)
    cbar.ax.set_ylabel(cbarlabel, rotation=-90, va="bottom")

    ax.set_xticks(np.arange(data.shape[1]), labels=col_labels)
    ax.set_yticks(np.arange(data.shape[0]), labels=row_labels)

    ax.tick_params(top=False, bottom=True,
                   labeltop=False, labelbottom=True)

    plt.setp(ax.get_xticklabels(), rotation=30, ha="right",
             rotation_mode="anchor")

    ax.spines[:].set_visible(False)

    ax.set_xticks(np.arange(data.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(data.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)

    return im, cbar


def annotate_heatmap(im, data=None, valfmt="{x:.2f}",
                     textcolors=("black", "white"),
                     threshold=None, **textkw):
    """
    A function to annotate a heatmap.

    Parameters
    ----------
    im
        The AxesImage to be labeled.
    data
        Data used to annotate.  If None, the image's data is used.  Optional.
    valfmt
        The format of the annotations inside the heatmap.  This should either
        use the string format method, e.g. "$ {x:.2f}", or be a
        `matplotlib.ticker.Formatter`.  Optional.
    textcolors
        A pair of colors.  The first is used for values below a threshold,
        the second for those above.  Optional.
    threshold
        Value in data units according to which the colors from textcolors are
        applied.  If None (the default) uses the middle of the colormap as
        separation.  Optional.
    **kwargs
        All other arguments are forwarded to each call to `text` used to create
        the text labels.
    """

    if not isinstance(data, (list, np.ndarray)):
        data = im.get_array()

    if threshold is not None:
        threshold = im.norm(threshold)
    else:
        threshold = im.norm(data.max())/2.

    kw = dict(horizontalalignment="center",
              verticalalignment="center")
    kw.update(textkw)

    if isinstance(valfmt, str):
        valfmt = ticker.StrMethodFormatter(valfmt)

    texts = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            kw.update(color=textcolors[int(im.norm(data[i, j]) > threshold)])
            text = im.axes.text(j, i, valfmt(data[i, j], None), **kw)
            texts.append(text)

    return texts

def plot_estimates(mu_p, sigma_p, s_v, sigma_v, s_a, sigma_a, p_single_source, s_v_est, s_a_est):
    """
    Plots the prior, likelihoods, and angular estimates.
    
    Visualises the generative model distributions along with the ideal 
    observer's inferences for a given experimental trial.
    """

    x = np.linspace(-120, 120, 10000)

    prior              = gaussian(x, mu_p, sigma_p)
    ideal_posterior_v  = gaussian(x, s_v, sigma_v)
    ideal_posterior_a  = gaussian(x, s_a, sigma_a)

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    ax.set_facecolor('#f0f0f0')

    plt.plot(x, prior, label="Prior", linestyle="dotted", color='black')

    plt.plot(x, ideal_posterior_v, label="Ideal Visual Posterior", color='blue')

    plt.plot(x, ideal_posterior_a, label="Ideal Auditory Posterior", color='green')

    idx_v = find_nearest_idx(x, s_v)
    plt.plot(x[idx_v], ideal_posterior_v[idx_v], label="Ideal Visual Estimate",
             linestyle='None', marker="o", markersize=7, alpha=.25, markeredgecolor="red", markerfacecolor="blue")
    idx_a = find_nearest_idx(x, s_a)
    plt.plot(x[idx_a], ideal_posterior_a[idx_a], label="Ideal Auditory Estimate",
             linestyle='None', marker="o", markersize=7, alpha=.25, markeredgecolor="red", markerfacecolor="green")      

    idx = find_nearest_idx(x, s_v_est)
    plt.plot(x[idx], ideal_posterior_v[idx_v], label="Actual Visual Estimate",
             linestyle='None', marker="*", markersize=10, markeredgecolor="red", markerfacecolor="blue")
    idx = find_nearest_idx(x, s_a_est)
    plt.plot(x[idx], ideal_posterior_a[idx_a], label="Actual Auditory Estimate",
             linestyle='None', marker="*", markersize=10, markeredgecolor="red", markerfacecolor="green")      

    if p_single_source >= .5:
        plt.title(f"Case in which it is more likely that a single source exists [P(C=1)={round(p_single_source*100,2)}%] (\"ventriloquist effect\").")
    else:
        plt.title(f"Case in which it is more likely that two independent sources exist [P(C=2)={100-round(p_single_source*100,2)}%].")    
    plt.xlabel("Degrees")
    plt.ylabel("P")

    plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))     

    plt.legend()

    plt.show()

def plot_simple_performance_metrics(conf_mat_C, mae_v, mae_a, mas_v, mas_a):
    """
    Plots performance metrics summarising ideal observer accuracy.
    
    Visualises confusion matrix for C and mean errors and sensory shifts across trials:
        conf_mat_C: Confusion matrix for estimating number of sources
        mae_v: Mean absolute error for visual location estimates
        mae_a: Mean absolute error for auditory location estimates
        mas_v: Mean absolute shift for visual location estimates 
        mas_a: Mean absolute shift for auditory location estimates
    """

    true        = ["C=1", "C=2"]
    estimated   = ["C=1", "C=2"]

    fig, ax = plt.subplots()

    im, cbar = heatmap(conf_mat_C, true, estimated, ax=ax,
                    cmap="YlGn", cbarlabel="Frequency (%)")
    texts = annotate_heatmap(im, valfmt="{x:.1f}%")

    ax.set_title("Confusion Matrix for C")
    ax.set_xlabel("Estimated Number of Sources")
    ax.set_ylabel("True Number of Sources")

    fig.tight_layout()
    plt.show()

    mae_values = [mae_v, mae_a]
    mae_labels = ["Visual", "Auditory"]
    mae_colors = ["blue", "green"]

    plt.figure(figsize=(6, 8))
    bars = plt.bar(mae_labels, mae_values, color=mae_colors)
    for bar, val in zip(bars, mae_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2, 
                f'Mean: {val:.2f}', ha='center', va='center', color='white', fontweight='bold')
    plt.title("Mean Absolute Errors (MAE)")
    plt.ylabel("Degrees")
    plt.show()

    mas_values = [mas_v, mas_a]

    plt.figure(figsize=(6, 8))
    bars = plt.bar(mae_labels, mas_values, color=mae_colors)
    for bar, val in zip(bars, mas_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2, 
                f'Mean: {val:.2f}', ha='center', va='center', color='white', fontweight='bold')
    plt.title("Mean Absolute Shifts (MAS)")
    plt.ylabel("Degrees")
    plt.show()

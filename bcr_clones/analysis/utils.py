"""Plotting utilities for BCR clone analysis."""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict, Any


def plot_barplot_from_series(
    counts: pd.Series,
    figsize: tuple = (18, 8),
    title: str = '',
    ylabel: str = '',
    xlabel: str = '',
    xrotation: int = 0,
    yrotation: int = 0,
    annot: bool = True,
    annot_format: str = "{:.1f}",
    annot_fontsize: int = 8,
    axes_titles_fontsize: int = 8,
    axes_ticklabels_fontsize: int = 8,
    title_fontsize: int = 12,
    color: str = 'teal',
    ax: Optional[plt.Axes] = None,
    annot_add_percent: bool = False,
    rotation: int = 0,
    ylim: Optional[tuple] = None,
    xlim: Optional[tuple] = None,
    pad: int = 0
) -> plt.Axes:
    """
    Creates a bar plot from a pandas Series with customizable formatting.
    
    Args:
        counts: Series to plot
        figsize: Figure size
        title: Plot title
        ylabel: Y-axis label
        xlabel: X-axis label
        xrotation: X-axis tick label rotation
        yrotation: Y-axis tick label rotation
        annot: Whether to annotate bars with values
        annot_format: Format string for annotations
        annot_fontsize: Font size for annotations
        axes_titles_fontsize: Font size for axis titles
        axes_ticklabels_fontsize: Font size for tick labels
        title_fontsize: Font size for plot title
        color: Bar color
        ax: Axes to plot on
        annot_add_percent: Add percentage to annotations
        rotation: Annotation text rotation
        ylim: Y-axis limits
        xlim: X-axis limits
        pad: Padding for annotations
        
    Returns:
        matplotlib Axes object
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    
    ax.bar(counts.index, counts, color=color)

    if annot:
        x_vals = list(counts.index)
        y_vals = list(counts.values)

        for i in range(len(y_vals)):
            annot_text = annot_format.format(y_vals[i])
            if annot_add_percent:
                percent = y_vals[i]/counts.sum()
                annot_text = annot_text + f' ({percent:.0%})'
            ax.annotate(annot_text, xy=(x_vals[i], y_vals[i]+pad), rotation=rotation,
                        ha='center', va='bottom', fontsize=annot_fontsize)

    ax.set_ylabel(ylabel, size=axes_titles_fontsize)
    ax.set_xlabel(xlabel, size=axes_titles_fontsize)
    
    for tick in ax.get_yticklabels():
        tick.set_rotation(yrotation)
    for tick in ax.get_xticklabels():
        tick.set_rotation(xrotation)
    
    ax.set_title(title, fontsize=title_fontsize)

    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontsize(axes_ticklabels_fontsize)

    if ylim is not None:
        ax.set_ylim(ylim)
    if xlim is not None:
        ax.set_xlim(xlim)

    return ax

def plot_clone_hist(
    clone_counts: pd.Series,
    ax: plt.Axes,
    x_range_start: int = 2,
    color: str = '#08a173',
    auto_space_ticks: bool = True,
    tick_labels_fontsize: int = 9,
    num_bins_if_large_range: int = 300
) -> None:
    """
    Plots a histogram of clone sizes.
    
    Args:
        clone_counts: Series of clone counts
        ax: Axes to plot on
        x_range_start: Minimum x value to show
        color: Bar color
        auto_space_ticks: Whether to automatically space x-axis ticks
        tick_labels_fontsize: Font size for tick labels
        num_bins_if_large_range: Number of bins to use if the range is large
    """
    max_val = max(clone_counts)

    if max_val < 50:

        # If x_range_start is whole number, subtract 0.5
        if x_range_start % 1 == 0:
            x_range_start_plot = x_range_start - 0.5
        else:
            x_range_start_plot = x_range_start

        plot_barplot_from_series(
            clone_counts.value_counts(),
            ax=ax, 
            title='', ylabel='', xlabel='', annot=False,
            xrotation=0, yrotation=0, color=color,
            ylim=None, xlim=(x_range_start_plot, None), pad=0
        )

        if auto_space_ticks:
            # Set x-axis ticks to whole numbers with reasonable spacing
            if max_val <= 9:
                ticks = list(range(int(x_range_start), max_val + 1))
            else:
                n_ticks = min(8, max_val - 1)  # Don't show more than 8 ticks
                step = max(1, (max_val - 2) // (n_ticks - 1))  # Calculate step size

                # Round step to nearest 2, 5, or 10
                if step <= 3:
                    step = 2
                elif step <= 7:
                    step = 5
                else:
                    step = 10

                ticks = list(range(int(x_range_start), max_val + 1, step))

                #Always include maximum value
                if max_val not in ticks:
                    last_tick = ticks[-1]
                    next_tick = last_tick + step
                    ticks.append(next_tick)
                    while next_tick <= max_val: # can this even happen? not sure
                        next_tick += step
                        ticks.append(next_tick)

            ax.set_xticks(ticks)
    else:
        ax.hist(clone_counts, bins=min(max_val, 100), edgecolor=None, color=color)
        if auto_space_ticks:
            ax.set_xlim(left=(-(max_val * 0.02))) 
    
    for tick in ax.get_xticklabels():
        tick.set_fontsize(tick_labels_fontsize)
    for tick in ax.get_yticklabels():
        tick.set_fontsize(tick_labels_fontsize)


def categ_stacked_barplot(df, x_cat_col, legend_cat_col,
                          normalize_to_100=False, calc_with_null_but_dont_plot_it=False,
                          add_value_labels=True, y_title='Count', x_title=None,
                          x_cat_col_4filename=None, legend_cat_col_4filename=None, legend_cat_order=None,
                          x_cat_order=None, x_rot=90, plot_title='', ax=None, figsize=(8, 5),
                          value_labels_fontsize=14, value_labels_rotation=None,
                          axesTicksFontSize=19, axesTitleFontSize=23,
                          bbox_to_anchor_bp=(1.05, 1), legendFontSize=15, legendTitleFontSize=17, legend_title=None,
                          legend_cat_colors=['teal', 'orange', 'orchid', 'springgreen', 'maroon', 'green',
                                             '#6d0186',  'deepskyblue','#653805', 'blue'],
                          output_folder=None, add_name=''):
    plt.close('all')

    ### Barplot by x categories + legend categories stacked
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        no_orig_ax = True
    else:
        no_orig_ax = False

    # Make an explicit copy of the DataFrame to avoid SettingWithCopyWarning
    df_copy = df.copy()
    
    # create a mock id column
    df_copy['barplot_func_ids_col'] = list(range(len(df_copy)))
    pivot = pivottable(df_copy, x_cat_col, legend_cat_col, 'barplot_func_ids_col')
    pivot.fillna(0, inplace=True)

    norm_text = ''
    if normalize_to_100:
        pivot = pivot.div(pivot.sum(axis=1), axis=0) * 100
        add_value_labels = False
        y_title = 'Percent'
        norm_text = '_norm'

    if legend_cat_order is not None:
        # remove categories that dont exist in df (and their color)
        unique_categs_in_df = df_copy[legend_cat_col].unique()

        remove_categs = []
        for i, cat in enumerate(legend_cat_order):
            if cat not in unique_categs_in_df:
                remove_categs.append(i)
            elif calc_with_null_but_dont_plot_it and cat in ['None', 'Null']:
                remove_categs.append(i)

        legend_cat_order = [cat for i, cat in enumerate(legend_cat_order) if i not in remove_categs]
        legend_cat_colors = [cat for i, cat in enumerate(legend_cat_colors) if i not in remove_categs]

        # reorder
        pivot = pivot[legend_cat_order]

    if x_cat_order is not None:
        pivot = pivot.reindex(x_cat_order)

    if x_cat_col_4filename is None:
        x_cat_col_4filename = x_cat_col

    if legend_cat_col_4filename is None:
        legend_cat_col_4filename = legend_cat_col
    
    if value_labels_rotation is None:
        value_labels_rotation = 0 if pivot.sum(axis=1).max() < 100 else 90
        value_labels_rotation = value_labels_rotation if pivot.shape[0] <= 40 else 90

    DFbarPlot(pivot, columns=None, plotTitle=plot_title,
                        ax=ax, plotOnaxes=ax, xTitle=x_cat_col if x_title is None else x_title, yTitle=y_title,
                        ylim=None, xRotation=x_rot, width=0.8,
                        showLegend=True, legendTitle=legend_title, titleFontSize=19,
                        legend_bbox_to_anchor=bbox_to_anchor_bp,
                        axesTitleFontSize=axesTitleFontSize, axesTicksFontSize=axesTicksFontSize,
                        legendFontSize=legendFontSize, legendTitleFontSize=legendTitleFontSize,
                        stacked=True, legend_frameon=True,
                        add_value_labels=add_value_labels, float_num_digits=0,
                        value_labels_fontsize=value_labels_fontsize, 
                        value_labels_rotation=value_labels_rotation,
                        color_list=legend_cat_colors,
                        legend_order=legend_cat_order, savePath=None,
                        value_labels_spacing=4 if value_labels_rotation == 90 else 2)
    if add_value_labels:
        ylims = ax.get_ylim()
        ax.set_ylim(ylims[0], ylims[1] * 1.06)
    ax.tick_params(axis=u'both', which=u'both', length=0)
    if no_orig_ax:
        fig.set_size_inches(figsize[0], figsize[1])

    if normalize_to_100:
        # Calculate the number of cells for each category in the legend
        legend_counts = df_copy.groupby(legend_cat_col).size()
        # Update the legend labels to include the number of cells
        handles, labels = ax.get_legend_handles_labels()
        new_labels = [f"{cat} (n={legend_counts[cat]})" if cat in legend_counts else cat for cat in labels]
        ax.legend(handles, new_labels, title=legend_title, bbox_to_anchor=bbox_to_anchor_bp, loc=2, frameon=True,
                  fontsize=legendFontSize, title_fontsize=legendTitleFontSize)

    if output_folder is not None:
        plt.savefig(os.path.join(output_folder,
                                 f'{x_cat_col_4filename}__{legend_cat_col_4filename}__stacked_barplot{norm_text}{add_name}.jpg'),
                    dpi=500,
                    bbox_inches='tight')

    return ax, pivot

def pivottable(data, rowsColName, colsColName, valuesColName, naValue=np.nan, aggfunc='count'):
    """
    :param data: pd.DataFrame
    :param rowsColName: name of columns to transform into rows
    :param colsColName: name of columns to transform into columns
    :param valuesColName: name of columns to transform into values
    :param naValue: value to set in cells with NA
    :param aggfunc: aggfunc can be 'count', 'mean'
    :return: new pivot table
    """
    pivot = data.pivot_table(index=rowsColName, columns=colsColName,
                             values=valuesColName, aggfunc=aggfunc)
    pivot[pivot.isna()] = naValue
    return pivot


def DFbarPlot(data, columns=None, figsize=(6, 4), plotTitle='',
              ax=None, xTitle=None, yTitle=None, ylim=None, xRotation=45, width=0.8,
              showLegend=True, legendLabels=None, legendTitle=None,
              grid=False, sns_style=None, titleFontSize=22,
              axesTitleFontSize=18, axesTicksFontSize=16,
              legendFontSize=16, legendTitleFontSize=17,
              legend_bbox_to_anchor=(1.05, 1), legend_frameon=False,
              stacked=False,
              add_value_labels=False, float_num_digits=2,
              value_labels_fontsize=12, value_labels_rotation=0, value_labels_color='black',
              savePath=None, color_list=['teal', 'orange', 'darkorchid', 'springgreen', 'maroon', 'deepskyblue', 'salmon', 'green'], 
              value_labels_spacing=2,
              plotOnaxes=None, legend_order=None,
              add_vlines_between_groups=False, vlines_color='#d9d9d9', vlines_linewidth=1, vlines_linestyle='--'):

    if sns_style is not None:
        sns.set_style(sns_style)

    if ax is None and plotOnaxes is not None: # retain backwards compatability for plotOnaxes (renamed to ax)
        ax = plotOnaxes

    if type(data) is pd.Series:
        data = pd.DataFrame(data)

    if columns is None:
        columns = data.columns

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    data[columns].plot.bar(stacked=stacked, grid=grid, ax=ax, 
                           width=width, color=color_list, linewidth=0)

    ax.set_title(plotTitle, fontsize=titleFontSize)

    for tick in ax.get_xticklabels():
        tick.set_rotation(xRotation)

    if xTitle is not None:
        ax.set_xlabel(xTitle)

    if yTitle is not None:
        ax.set_ylabel(yTitle)

    if ylim is not None:
        ax.set_ylim(ylim)

    if showLegend is False:
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    else:
        ax.legend_.remove()
        if legendLabels is not None:
            ax.legend(legendLabels,
                      bbox_to_anchor=legend_bbox_to_anchor, loc=2, borderaxespad=0.,
                      frameon=legend_frameon, fontsize=legendFontSize)
        else:
            ax.legend(bbox_to_anchor=legend_bbox_to_anchor, loc=2, borderaxespad=0.,
                      frameon=legend_frameon, fontsize=legendFontSize)

        legText = ax.get_legend().get_texts()
        legText = bin_text_to_yes_no(legText)
        if legendTitle is not None:
            ax.get_legend().set_title(legendTitle)
            plt.setp(ax.get_legend().get_title(),
                     fontsize=legendTitleFontSize)

    xticksText = ax.get_xticklabels()
    xticksText = bin_text_to_yes_no(xticksText)
    ax.set_xticklabels(xticksText)

    ax.tick_params(axis='both', which='major', labelsize=axesTicksFontSize)
    ax.xaxis.label.set_size(axesTitleFontSize)
    ax.yaxis.label.set_size(axesTitleFontSize)

    if add_value_labels:
        if not stacked:
            bar_plot_add_value_labels(ax, float_num_digits=float_num_digits,
                                      fontsize=value_labels_fontsize,
                                      value_labels_rotation=value_labels_rotation,
                                      spacing=value_labels_spacing,
                                      color=value_labels_color)
        else:
            x_vals = list(data[columns].index)
            y_vals = list(data[columns].sum(axis=1).values)

            for i in range(len(y_vals)):
                annot_text = format(y_vals[i], "." + str(float_num_digits) + "f")
                text = ax.annotate(annot_text, xy=(i, y_vals[i]),
                                   ha='center', va='bottom', fontsize=value_labels_fontsize)
                text.set_rotation(value_labels_rotation)

    if showLegend and (legend_order is not None):
        reorder_legend(order=legend_order, legend_title=legendTitle, bbox_to_anchor=legend_bbox_to_anchor, ax=ax,
                       legend_fontsize=legendFontSize, legend_title_fontsize=legendTitleFontSize,
                       frameon=legend_frameon)

    if add_vlines_between_groups:
        for i in range(data.shape[0]):
            ax.axvline(x=i+0.5, color=vlines_color, linewidth=vlines_linewidth, linestyle=vlines_linestyle)

    save_plt(save_path=savePath)

    return ax


def save_plt(save_path=None, dpi=300, show_if_none=False):
    if save_path is None and show_if_none:
        plt.show()
    elif save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')


def bin_text_to_yes_no(textList):
    if (len(textList) == 2):
        if (textList[0].get_text() == '0' and textList[1].get_text() == '1'):
            textList[0].set_text('No')
            textList[1].set_text('Yes')
        elif (textList[0].get_text() == '1' and textList[1].get_text() == '0'):
            textList[0].set_text('Yes')
            textList[1].set_text('No')
    return(textList)


def reorder_legend(
    ax: Optional[plt.Axes] = None,
    order: Optional[List[str]] = None,
    unique: bool = False,
    legend_fontsize: int = 12,
    legend_title_fontsize: int = 15,
    bbox_to_anchor: tuple = (1.05, 1),
    frameon: bool = False,
    legend_title: Optional[str] = None
) -> tuple:
    """
    Reorder the labels in a legend. Recreates the existing legend.

    Source is an answer in https://stackoverflow.com/questions/22263807/how-is-order-of-items-in-matplotlib-legend-determined
    and I added my own modifications to it.

    @param ax: matplotlib axes object. If none is given, the last available one is used (plt.gca())
    @param order: Legend labels new order
    @param unique: bool. If True, keep only the first of each label's handle (assuming there are duplicates)
    @param legend_fontsize: legend labels fontsize
    @param legend_title_fontsize: legend title fontsize
    @param bbox_to_anchor: legend bbox_to_anchor parameter for determining its position (tuple)
    @param frameon: bool. Whether the legend is added with a frame or not
    @param legend_title: str. Title of the legend
    @return: handles, labels
    """
    def unique_everseen(seq, key=None):
        seen = set()
        seen_add = seen.add
        return [x for x,k in zip(seq,key) if not (k in seen or seen_add(k))]

    if ax is None:
        ax=plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    labels, handles = zip(*sorted(zip(labels, handles), key=lambda t: t[0])) # sort both labels and handles by labels

    if order is not None: # Sort according to a given list (not necessarily complete)
        keys=dict(zip(order,range(len(order))))
        labels, handles = zip(*sorted(zip(labels, handles), key=lambda t,keys=keys: keys.get(t[0],np.inf)))

    if unique:
        labels, handles= zip(*unique_everseen(zip(labels,handles), key=labels)) # Keep only the first of each handle

    ax.legend(handles, labels, bbox_to_anchor=bbox_to_anchor, loc=2,
              borderaxespad=0., frameon=frameon, fontsize=legend_fontsize)

    legText = ax.get_legend().get_texts()
    bin_text_to_yes_no(legText)
    if legend_title is not None:
        ax.get_legend().set_title(legend_title)
        plt.setp(ax.get_legend().get_title(), fontsize=legend_title_fontsize)

    return handles, labels


def bar_plot_add_value_labels(ax, spacing=2, float_num_digits=2,
                              fontsize=12, value_labels_rotation=0,
                              float_to_percentage=False, color='black',
                              x_move_left=False):
    """Add labels to the end of each bar in a bar chart.

    Arguments:
        ax (matplotlib.axes.Axes): The matplotlib object containing the axes
            of the plot to annotate.
        spacing (int): The distance between the labels and the bars.
        float_num_digits (int): if numbers to present are float - number
                                of digits to show
        float_to_percentage (bool): show float as percentage
        x_move_left (bool): if true, value will be shown at the left side of the bar top
    """

    # For each bar: Place a label
    for rect in ax.patches:
        # Get X and Y placement of label from rect.
        y_value = rect.get_height()
        x_value = rect.get_x() + rect.get_width() / 2

        if x_move_left:
            x_value = x_value - (rect.get_width() / 4)

        # Number of points between bar and label. Change to your liking.
        space = spacing
        # Vertical alignment for positive values
        va = 'bottom'

        # If value of bar is negative: Place label below bar
        if y_value < 0:
            # Invert space to place label below
            space *= -1
            # Vertically align label at top
            va = 'top'

        # Use Y value as label and format number with one decimal place
        if type(y_value) == np.float64 or type(y_value) == float:
            if float_to_percentage:
                label = format(100 * y_value, "." + str(float_num_digits) + "f") + '%'
            else:
                label = format(y_value, "." + str(float_num_digits) + "f")
        else:
            label = str(y_value)

        # Create annotation
        text = ax.annotate(
            label,  # Use `label` as label
            (x_value, y_value),  # Place label at end of the bar
            xytext=(0, space),  # Vertically shift label by `space`
            textcoords="offset points",  # Interpret `xytext` as offset in points
            ha='center',  # Horizontally center label
            va=va,  # Vertically align label differently for
            fontsize=fontsize,
            color=color)  # positive and negative values.

        text.set_rotation(value_labels_rotation)

    ylim = ax.get_ylim()
    ylim_new = [ylim[0], ylim[1] * 1.1]
    ax.set_ylim(ylim_new)
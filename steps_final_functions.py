import pandas as pd
import pingouin as pg
from statsmodels.formula.api import mixedlm
import numpy as np
from datetime import datetime, time, timedelta
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import glob
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from variability_analysis_functions import (alpha_gini_index)
import powerlaw

def read_demo_ondri_data(demo_path):
    ###########################################
    # read in the cleaned data file for the HANNDS methods paper
    # this woudl read in the elegible subejcts with demogrpahic data
    # demodata = read_orig_clean_demo()
    # Import data files - use this if file already created
    demodata = pd.read_csv(demo_path + "OND09_ALL_01_CLIN_DEMOG_2025_CLEAN_HANDDS_METHODS_N245.csv")

    for i, subject in enumerate(demodata['SUBJECT']):
        parts = subject.split('_', 2)  # Split into at most 3 parts
        if len(parts) == 3:
            subject = parts[0] + '_' + parts[1] + parts[2]  # Recombine without the second underscore
        demodata.loc[i, 'SUBJECT'] = subject

    # merge dual diagonsis - other MCI
    demodata['COHORT'] = demodata['COHORT'].replace('MCI;CVD', 'CVD')
    demodata['COHORT'] = demodata['COHORT'].replace('MCI;PD', 'PD')
    demodata['COHORT'] = demodata['COHORT'].replace('AD;MCI', 'MCI')
    # collapse AD MCI
    demodata['COHORT'] = demodata['COHORT'].replace('AD', 'MCI')
    demodata['COHORT'] = demodata['COHORT'].replace('MCI', 'AD/MCI')

    return demodata

def create_table(data, cont_vars, categ_vars):
    # ---- Continuous variables: mean ± std ----
    cont_summary = (data[cont_vars].agg(['count', 'mean', 'std']).round(4))
    cont_summary = cont_summary.T.reset_index()
    cont_summary.columns = ['variable', 'count', 'mean', 'std']
    def categ_pert_table(df, categorical_cols):
        all_tables = []

        for col in categorical_cols:
            value_counts = df[col].value_counts(dropna=False)
            percentages = df[col].value_counts(normalize=True, dropna=False).mul(100).round(1)
            summary_pct = pd.DataFrame({'variable': col,'category': value_counts.index,'count': value_counts.values,
                                        'percent': percentages.values})
            all_tables.append(summary_pct)
        # Combine all summaries
        pct = pd.concat(all_tables, ignore_index=False)
        # Optional: rearrange columns
        return pct

    # ---- Categorical variables: %
    categ_summary = categ_pert_table(data, categ_vars)

    return categ_summary, cont_summary

def build_table(df, cont_vars, categ_vars, cohort_col='COHORT'):

    cohorts = ['ALL'] + list(df[cohort_col].dropna().unique())
    tables = []
    for cohort in cohorts:
        if cohort == 'ALL':
            subset = df
        else:
            subset = df[df[cohort_col] == cohort]
        cat_summary, cont_summary = create_table(subset,cont_vars,categ_vars)
        # Combine count and %
        cat_summary['value'] = (cat_summary['count'].astype(str) + ' (' + cat_summary['percent'].round(1).astype(str) + '%)')
        cat_summary = cat_summary[['variable', 'category', 'value']]
        cat_summary.columns = ['variable','category',cohort]

        # Continuous vars
        cont_summary['category'] = 'Mean ± SD'
        cont_summary['value'] = (cont_summary['mean'].round(1).astype(str)+ ' ± '+ cont_summary['std'].round(1).astype(str))
        cont_summary = cont_summary[['variable', 'category', 'value']]
        cont_summary.columns = ['variable','category',cohort]

        summary = pd.concat([cat_summary, cont_summary],ignore_index=True)
        tables.append(summary)

    # Merge ALL + cohorts side-by-side
    final_table = tables[0]

    for tbl in tables[1:]:
        final_table = final_table.merge(tbl,on=['variable', 'category'],how='outer')

    return final_table



def steps_in_bouts (bouts_df, bin_width_time):

    # bin by duration
    bin_width_count = []
    bin_width_sum = []

    temp_list = bin_width_time + [9999]
    for i, step in enumerate(temp_list):

       # select only the rows that meet criteria
       ed = step
       if i == 0:
           st = 0
       elif i == 9999:
           st = step
           ed = 9999
       else:
           st = bin_width_time[i - 1]

       bouts_df['bout_dur'] = (bouts_df['end_time'] - bouts_df['start_time']).dt.total_seconds()
       temp = bouts_df[(bouts_df['bout_dur'] > st) & (bouts_df['bout_dur'] <= ed)]
       bin_width_count.append(len(temp))
       bin_width_sum.append(temp['step_count'].sum())

    return bin_width_count, bin_width_sum

def _2wayanova(df, f_within, f_between, central, variance, dep_var):

    # =====================================================
    # RESULT STORAGE
    # =====================================================
    anova = []
    stats = []
    posthoc = []

    # =====================================================
    # ANALYSIS LOOP
    # =====================================================
    for dv in dep_var:

        print(f'Analyzing {dv}')

        #==================================================
        # PINGUIN 2 way mixed
        #==================================================

        # ANOVA
        aov = pg.mixed_anova(data=df, dv=dv, within=f_within, between=f_between, subject='subject')
        aov['Variable'] = dv
        anova.append(aov)

        # Descriptives
        desc = (df.groupby([f_within])[dv].agg(['count', central, variance]).reset_index())
        desc['Variable'] = dv
        stats.append(desc)
        desc = (df.groupby([f_between])[dv].agg(['count', central, variance]).reset_index())
        desc['Variable'] = dv
        stats.append(desc)
        desc = (df.groupby([f_between, f_within])[dv].agg(['count', central, variance]).reset_index())
        desc['Variable'] = dv
        stats.append(desc)

        # Pairwise tests
        ph = pg.pairwise_tests(data=df, dv=dv, within=f_within, between=f_between, subject='subject', interaction=True, padjust='holm')
        ph['Variable'] = dv
        posthoc.append(ph)

    anova_df = pd.concat(anova, ignore_index=True)
    stats_df = pd.concat(stats, ignore_index=True)
    posthoc_df = pd.concat(posthoc, ignore_index=True)

    return anova_df, stats_df, posthoc_df


def _1wayanova(df, factor, within, central, variance, dep_var):

    # =====================================================
    # RESULT STORAGE
    # =====================================================
    anova = []
    stats = []
    posthoc = []

    # =====================================================
    # ANALYSIS LOOP
    # =====================================================
    for dv in dep_var:

        print(f'Analyzing {dv}')

        #==================================================
        # PINGUIN 2 way mixed
        #==================================================

        # ANOVA
        if within:
            aov = pg.rm_anova(data=df, dv=dv, within=factor, subject='subject', detailed=True)
        else:
            aov = pg.anova(data=df, dv=dv, between=factor, detailed=True)

        aov['Variable'] = dv
        anova.append(aov)

        # Descriptives
        desc = (df.groupby([factor])[dv].agg(['count', central, variance]).reset_index())
        desc['Variable'] = dv
        stats.append(desc)

        # Pairwise tests
        if within:
            ph = pg.pairwise_tests(data=df, dv=dv, within=factor, subject='subject', padjust='holm')
        else:
            ph = pg.pairwise_tests(data=df, dv=dv, between =factor, padjust='holm')
        ph['Variable'] = dv
        posthoc.append(ph)

    anova_df = pd.concat(anova, ignore_index=True)
    stats_df = pd.concat(stats, ignore_index=True)
    posthoc_df = pd.concat(posthoc, ignore_index=True)

    return anova_df, stats_df, posthoc_df

def mean_vs_median (df, var, groups, note):
    # compare median and mean for total
    summary = (df.groupby(groups)[var].agg(mean_total="mean", median_total="median", std_total="std").reset_index())
    summary["diff"] = (summary["mean_total"] - summary["median_total"])
    summary["p_diff"] = (summary['diff'] / summary["mean_total"])*100
    corr = summary["mean_total"].corr(summary["median_total"])

    fig, axs = plt.subplots(1, 5, figsize=(25, 5), sharex=False)

    axs[0].scatter(summary["mean_total"], summary["median_total"])
    axs[0].set_xlabel("Mean Steps")
    axs[0].set_ylabel("Median Steps")
    axs[0].set_title(f"A) Mean vs Median Steps (r = {corr:.3f})")
    max = summary["median_total"].max()
    axs[0].plot([0,max], [0,max], 'r--')

    axs[1].scatter(summary["mean_total"], summary["std_total"])
    axs[1].set_xlabel("Mean Steps")
    axs[1].set_ylabel("STD Steps")
    axs[1].set_title(f"A) Mean vs STD Steps (r = {corr:.3f})")

    axs[2].hist(summary["diff"], bins=15)
    axs[2].set_xlabel("Mean - Median Steps")
    axs[2].set_ylabel("Count")
    axs[2].set_title("B) Distribution of Mean-Median Differences")

    axs[3].scatter(summary["diff"], summary["std_total"])
    axs[3].set_xlabel("Difference")
    axs[3].set_ylabel("STD")
    axs[3].set_title("C) Mean-median diff versus STD")

    axs[4].scatter(summary["p_diff"], summary["std_total"])
    axs[4].set_xlabel("Percent Difference")
    axs[4].set_ylabel("STD")
    axs[4].set_title("C) Mean-median % diff versus STD")

    fig.suptitle(f"Summary for {var}" + note, fontsize=14)
    plt.tight_layout()
    plt.show()

    return fig

def calc_night_steps(df):
    df_24 = df.loc[df['period'].str.strip().str.lower() == '24hr',['subject', 'COHORT', 'total']]
    df_wake = df.loc[df['period'].str.strip().str.lower() == 'wake',['subject', 'total']]
    night_df = df_24.merge(df_wake, on='subject', suffixes=('_24hr', '_wake'))
    night_df['total'] = (night_df['total_24hr'] - night_df['total_wake'])
    night_df = night_df[['subject', 'COHORT', 'total']]
    night_df['period'] = 'night'
    return pd.concat([df, night_df], ignore_index=True)

def paper_results_fig2(summary, output_path, file_label):
    # plot 1 all subjects
    temp = pd.DataFrame(
        {'Total': summary['total_mean'], 'Bouted': summary['all_bouted_mean'], 'Unbouted': summary['unbouted_mean']})
    # Melt the DataFrame to long format for seaborn
    melted_df = temp.melt(var_name='Window', value_name='Total steps')
    # Create the swarm plot
    plt.figure(figsize=(6, 5))
    sns.boxplot(data=melted_df, x="Window", y="Total steps", showcaps=True, hue="Window",
                boxprops={'facecolor': 'None'},  # transparent box so swarm is visible
                showfliers=False)  # hide outliers (swarm will show them)
    # Overlay swarm plot
    sns.swarmplot(x='Window', y='Total steps', data=melted_df, hue="Window", size=4)
    plt.ylim(bottom=0, top=12000)
    plt.xlabel('Analysis Window', fontsize=14)
    plt.ylabel('Average unilateral steps / day', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path + file_label+"_all_bouted_unbouted_scatter", dpi=300, bbox_inches="tight")
    plt.close

    return

def paper_results_fig3(temp, outcome, bout_list, output_path, file_label):
    ######################################################################################
    # Bout histogram - Total and percent steps - MEANS AND STD
    plot_labels = ['Unbouted', '<5', '5-10', '10-30', '30-60', '60-180', '180-600', '>600']
    cohort_names =["Community Dwelling", "AD/MCI", "CVD", "PD"]
    color_list = [ 'blue', 'orange', 'green', 'purple']

    cohort_mean = temp.groupby('COHORT').mean(numeric_only=True)
    cohort_std = temp.groupby('COHORT').std(numeric_only=True)

    fig, axs = plt.subplots(1, 4, figsize=(12, 4), sharey=True)
    axs = np.atleast_1d(axs)
    if outcome == 'mean':
        ylabel_text = 'Unilateral steps / day'
        miny = 0
        maxy = 2250
    elif outcome == 'percent':
        ylabel_text = '% Unilateral steps / day'
        miny = 0
        maxy = 50
    else:
        ylabel_text = 'Inter-day variability (CV)'
        miny = 0
        maxy = 300

    for idx, cohort in enumerate(cohort_names):
        means = cohort_mean.loc[cohort]
        stds = cohort_std.loc[cohort]
        ticks = list(range(len(plot_labels)))
        axs[idx].bar(means.index, means.values, yerr=[np.zeros(len(stds)), stds.values], capsize=5, color=color_list[idx], edgecolor='black')
        axs[idx].set_title(str(cohort))
        axs[idx].set_xlabel('Bout length (sec)', fontsize=12)
        axs[idx].set_ylabel(ylabel_text, fontsize=12)
        axs[idx].set_xticks(ticks=ticks, labels=plot_labels, fontsize=8)
        axs[idx].tick_params(axis='x', rotation=45)
        axs[idx].set_ylim(bottom=miny, top=maxy)

    plt.tight_layout()
    plt.savefig(output_path + file_label +"bouted_unbouted_"+outcome+"_steps_by_cohort_histogram", dpi=300, bbox_inches="tight")
    plt.close()



def all_bouts_histogram(study, root, nimbal_drive, paper_path, master_subj_list):

    all_bouts = []

    # check - but use this one - \prd\nimbalwear\OND09
    if study == 'OND09':
        path1 = root + '\\nimbalwear\\OND09\\analytics\\'
    elif study == 'SA-PRO1':
        path1 = root + '\\nimbalwear\\SA-PR01-022\\data\\'
    else:
        breakpoint()

    # log_out_path = nimbal_drive + paper_path + 'Log_files\\'
    summary_path = nimbal_drive + paper_path + 'Summary_data\\'
    bout_path = 'gait\\bouts\\'
    subj_data = []
    for j, subject in enumerate(master_subj_list):
        visit = '01'
        print('Subject: ' + subject)
        try:
            bouts = pd.read_csv(path1 + bout_path + subject + '_' + visit + '_GAIT_BOUTS.csv')
        except:
            bouts = None
            continue

        # BOUTS **********************
        bouts['date'] = pd.to_datetime(bouts['start_time']).dt.date
        bouts['start_time'] = pd.to_datetime(bouts['start_time'])
        bouts['end_time'] = pd.to_datetime(bouts['end_time'])
        bouts['duration'] = (bouts['end_time'] - bouts['start_time']).dt.total_seconds()

        #gini on all bout data for a person




        #find the % accoutn for by 30 sec for each subject separateley
        # proportion of values <= 30
        prop_leq_30 = 100 * np.mean(bouts['duration'] <= 30)

        #subj_x = np.sort(bouts["duration"].values)  # sort values
        #subj_cdf = np.arange(1, len(subj_x) + 1) / len(subj_x)  # cumulative proportion (0..1)
        #subj_cdf = subj_cdf * 100
        #target = 0.97

        #idx = np.searchsorted(subj_cdf, target)
        #value = subj_x[idx]
        subj_data.append(prop_leq_30)

        #combine the pd dataframe each loop
        all_bouts.append(bouts['duration'])

    #plot
    # find percentgae for all bouts
    print(len(subj_data))
    all = pd.concat(all_bouts, ignore_index=True).to_frame(name="duration")
    #val = all["duration"]
    #log_vals = np.log(val)
    #max_val = all["duration"].max()
    #min_val = all["duration"].min()

    x = np.sort(all["duration"].values)  # sort values
    cdf = np.arange(1, len(x) + 1) / len(x)  # cumulative proportion (0..1)
    cdf = cdf*100

    target = 0.97
    idx = np.searchsorted(cdf, target)
    value = x[idx]
    print(f"Value accounting for {target * 100:.0f}% of data:", value)

    fig, axes = plt.subplots(1,2, figsize=(9, 6),
                            gridspec_kw={'width_ratios': [3, 1]})
    axes[0].step(x, cdf, where="post", linewidth=4)  # step plot
    axes[0].set_xlabel("Bout duration - seconds", fontsize=14)
    axes[0].set_ylabel("Cumulative Proportion  %", fontsize=14)
    axes[0].axvline(x=30, color='red', linestyle='--', linewidth=4)
    axes[0].set_ylim(0, 100)  # full range
    axes[0].set_xlim(0, 180)  # (min, max)
    axes[0].tick_params(axis="x", labelsize=14)
    axes[0].tick_params(axis="y", labelsize=14)

    sns.boxplot(y=subj_data, color='lightblue', showcaps=True,showfliers=False, ax=axes[1])  # hide outliers (swarm will show them)
    # Overlay swarm plot
    sns.stripplot(y=subj_data, color="black", size=4, jitter=True, ax=axes[1])
    axes[1].set_ylim(bottom=80, top=100)
    # plt.title('Steps / day comparing time window')
    #axes[1].set_xlabel('Percent bouts <= 30 secs', fontsize=14)
    axes[1].tick_params(axis="y", labelsize=14)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.show()

    return

def all_bouts_histogram(study, root, nimbal_drive, paper_path, master_subj_list):

    all_bouts = []

    # check - but use this one - \prd\nimbalwear\OND09
    if study == 'OND09':
        path1 = root + '\\nimbalwear\\OND09\\analytics\\'
    elif study == 'SA-PRO1':
        path1 = root + '\\nimbalwear\\SA-PR01-022\\data\\'
    else:
        breakpoint()

    # log_out_path = nimbal_drive + paper_path + 'Log_files\\'
    summary_path = nimbal_drive + paper_path + 'Summary_data\\'
    bout_path = 'gait\\bouts\\'
    subj_data = []
    for j, subject in enumerate(master_subj_list):
        visit = '01'
        print('Subject: ' + subject)
        try:
            bouts = pd.read_csv(path1 + bout_path + subject + '_' + visit + '_GAIT_BOUTS.csv')
        except:
            bouts = None
            continue

        # BOUTS **********************
        bouts['date'] = pd.to_datetime(bouts['start_time']).dt.date
        bouts['start_time'] = pd.to_datetime(bouts['start_time'])
        bouts['end_time'] = pd.to_datetime(bouts['end_time'])
        bouts['duration'] = (bouts['end_time'] - bouts['start_time']).dt.total_seconds()

        #gini on all bout data for a person




        #find the % accoutn for by 30 sec for each subject separateley
        # proportion of values <= 30
        prop_leq_30 = 100 * np.mean(bouts['duration'] <= 30)

        #subj_x = np.sort(bouts["duration"].values)  # sort values
        #subj_cdf = np.arange(1, len(subj_x) + 1) / len(subj_x)  # cumulative proportion (0..1)
        #subj_cdf = subj_cdf * 100
        #target = 0.97

        #idx = np.searchsorted(subj_cdf, target)
        #value = subj_x[idx]
        subj_data.append(prop_leq_30)

        #combine the pd dataframe each loop
        all_bouts.append(bouts['duration'])

    #plot
    # find percentgae for all bouts
    print(len(subj_data))
    all = pd.concat(all_bouts, ignore_index=True).to_frame(name="duration")
    #val = all["duration"]
    #log_vals = np.log(val)
    #max_val = all["duration"].max()
    #min_val = all["duration"].min()

    x = np.sort(all["duration"].values)  # sort values
    cdf = np.arange(1, len(x) + 1) / len(x)  # cumulative proportion (0..1)
    cdf = cdf*100

    target = 0.97
    idx = np.searchsorted(cdf, target)
    value = x[idx]
    print(f"Value accounting for {target * 100:.0f}% of data:", value)

    fig, axes = plt.subplots(1,2, figsize=(9, 6),
                            gridspec_kw={'width_ratios': [3, 1]})
    axes[0].step(x, cdf, where="post", linewidth=4)  # step plot
    axes[0].set_xlabel("Bout duration - seconds", fontsize=14)
    axes[0].set_ylabel("Cumulative Proportion  %", fontsize=14)
    axes[0].axvline(x=30, color='red', linestyle='--', linewidth=4)
    axes[0].set_ylim(0, 100)  # full range
    axes[0].set_xlim(0, 180)  # (min, max)
    axes[0].tick_params(axis="x", labelsize=14)
    axes[0].tick_params(axis="y", labelsize=14)

    sns.boxplot(y=subj_data, color='lightblue', showcaps=True,showfliers=False, ax=axes[1])  # hide outliers (swarm will show them)
    # Overlay swarm plot
    sns.stripplot(y=subj_data, color="black", size=4, jitter=True, ax=axes[1])
    axes[1].set_ylim(bottom=80, top=100)
    # plt.title('Steps / day comparing time window')
    #axes[1].set_xlabel('Percent bouts <= 30 secs', fontsize=14)
    axes[1].tick_params(axis="y", labelsize=14)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.show()

    return
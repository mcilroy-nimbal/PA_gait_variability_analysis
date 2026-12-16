import pandas as pd
import pingouin as pg
from statsmodels.formula.api import mixedlm
import numpy as np
from datetime import datetime, time, timedelta
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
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


def paper_fig4_cumulative_bouts(all_bouts, subj_data, output_path, file_label):
    all = pd.concat(all_bouts, ignore_index=True).to_frame(name="duration")

    x = np.sort(all["duration"].values)  # sort values
    cdf = np.arange(1, len(x) + 1) / len(x)  # cumulative proportion (0..1)
    cdf = cdf * 100

    target = 0.97
    idx = np.searchsorted(cdf, target)
    value = x[idx]
    print(f"Value accounting for {target * 100:.0f}% of data:", value)

    fig, axs = plt.subplots(1, 2, figsize=(9, 6),
                            gridspec_kw={'width_ratios': [3, 1]})
    axs[0].step(x, cdf, where="post", linewidth=4)  # step plot
    axs[0].set_xlabel("Bout duration - seconds", fontsize=14)
    axs[0].set_ylabel("Cumulative Proportion  %", fontsize=14)
    axs[0].axvline(x=30, color='red', linestyle='--', linewidth=4)
    axs[0].set_ylim(0, 100)  # full range
    axs[0].set_xlim(0, 180)  # (min, max)
    axs[0].tick_params(axis="x", labelsize=14)
    axs[0].tick_params(axis="y", labelsize=14)

    sns.boxplot(y=subj_data, color='lightblue', showcaps=True, showfliers=False,
                ax=axs[1])  # hide outliers (swarm will show them)
    # Overlay swarm plot
    sns.stripplot(y=subj_data, color="black", size=4, jitter=True, ax=axs[1])
    axs[1].set_ylim(bottom=80, top=100)
    axs[1].set_title('% trials <= 30 s')
    # axes[1].set_xlabel('Percent bouts <= 30 secs', fontsize=14)
    axs[1].tick_params(axis="y", labelsize=14)

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(output_path + file_label + "cumulative_bouts_30secs", dpi=300, bbox_inches="tight")
    plt.close()

def paper_results_fig5(temp, outcome, var_list, output_path, file_label):

    ######################################################################################
    # Bout histogram - Total and percent steps - MEANS AND STD
    plot_labels = ['Unbouted', 'Short', 'Medium', 'Long']
    cohort_names =["Community Dwelling", "AD/MCI", "CVD", "PD"]
    color_list = [ 'blue', 'orange', 'green', 'purple']

    cohort_mean = temp.groupby('Cohort').mean(numeric_only=True)
    cohort_std = temp.groupby('Cohort').std(numeric_only=True)


    if outcome == 'mean':
        ylabel_text = 'Unilateral steps / day'
        miny = 0
        maxy = 5000
    elif outcome == 'percent':
        ylabel_text = '% Unilateral steps / day'
        miny = 0
        maxy = 75

    fig, ax = plt.subplots(figsize=(10, 6))
    ticks = np.arange(len(plot_labels))

    for idx, cohort in enumerate(cohort_names):
        means = cohort_mean.loc[cohort]
        stds = cohort_std.loc[cohort]
        ticks = list(range(len(plot_labels)))
        '''ax.errorbar(means.values, yerr=stds.values, fmt='-o',
            color=color_list[idx],  # colored lines/markers
            ecolor='black',  # black SD bars
            elinewidth=0.8,  # thin error bars
            capsize=3,
            linewidth=1.0,  # thinner lines
            markersize=4,
            label=cohort)'''

        ax.plot(ticks,means.values, markersize=4, linewidth=3.0,
                    color=color_list[idx],  # colored lines/markers
                    label=cohort)

        ax.set_xlabel('Bout length category', fontsize=12)
        ax.set_ylabel(ylabel_text, fontsize=12)
        ax.set_xticks(ticks)
        ax.set_xticklabels(plot_labels)
        ax.set_ylim(bottom=miny, top=maxy)

        ax.legend(title='Cohort')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()

    plt.savefig(output_path + file_label +"bouted_unbouted_"+outcome+"_steps_by_cohort_line", dpi=300, bbox_inches="tight")
    plt.close()



def gini_index(bouts):
    # gini on all bout data for a person
    xmin = None
    if xmin == None:
        fit = powerlaw.Fit(bouts['duration'])
    else:
        fit = powerlaw.Fit(bouts['duration'], xmin=xmin)

    # gini
    data = np.sort(bouts['duration'])  # Sort values
    n = len(data)
    cumulative = np.cumsum(data)
    gini = (2 * np.sum((np.arange(1, n + 1) * data)) / (n * np.sum(data))) - (n + 1) / n
    alpha = fit.power_law.alpha
    xmin = fit.power_law.xmin
    sigma = fit.power_law.sigma
    # likeli = fit.power_law.loglikelihoods
    return (n, fit, alpha, gini, xmin, sigma)

def tabulate_by_cohort(data, vars):
    summary_rows = []
    for var in vars:
        stats = (data.groupby('Cohort')[var].agg(['count', 'mean', 'std']).reset_index())
        stats['Variable'] = var
        summary_rows.append(stats)

    summary_table = pd.concat(summary_rows, ignore_index=True)
    summary_table = summary_table[['Variable', 'Cohort', 'count', 'mean', 'std']]
    summary_table = summary_table.round(3)

    return summary_table

def correlations (summary, cols):
    corrs = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i+1:]:
            tmp = summary[[c1, c2]].dropna()
            stats = pg.corr(tmp[c1], tmp[c2])
            stats['var1'] = c1
            stats['var2'] = c2
            corrs.append(stats)

    corr_df = pd.concat(corrs, ignore_index=True)
    # Reorder columns
    corr_df = corr_df[['var1', 'var2', 'n', 'r', 'CI95%', 'p-val', 'BF10', 'power']]
    # Round numeric columns
    corr_df = corr_df.round({'r': 4,'p-val': 4,'BF10': 3,'power': 3})

    return corr_df

def cluster_analysis(df,cols, ncluster, output_path, file_label, selected):

    # Cluster analysis
    subset_cluster = df[cols]

    # sum across subject days
    print('Run and plot cluster analysis....')
    cluster_data = subset_cluster
    ncluster = ncluster
    data_out, labels = clustering(cluster_data, ncluster=ncluster)

    subject_clusters = pd.DataFrame({'SUBJECT': df['subject_'], 'GROUP': labels})
    hue = []
    for idx in range(ncluster):
        subject_clusters['GROUP'] = subject_clusters['GROUP'].replace({idx: str(idx)})
        data_out['cluster'] = data_out['cluster'].replace({idx: str(idx)})
        hue.append(str(idx))

    x = np.arange(len(cols))
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=data_out, x='feature', y='value', hue='cluster', hue_order=hue, palette='Set2', linewidth=5)
    plt.xlabel('Bout durations', fontsize=18)
    plt.ylabel('Strides/day', fontsize=18)
    plt.xticks(ticks=x, labels=cols, fontsize=16)
    plt.yticks(fontsize=18)
    plt.title('Bout pattern clusters', fontsize=24)
    plt.legend(title='Cluster', title_fontsize=18, fontsize=18)
    plt.savefig(output_path + file_label + "_cluster_all_subjects_steps_nclusters_"+str(ncluster)+".png", dpi=300, bbox_inches="tight")
    plt.close()

    table1, table2 = get_demo_by_group(ncluster, selected, subject_clusters)
    table1.to_csv(output_path + "Table_"+file_label + "_subjects_by_clusters_n"+str(ncluster)+"_cont.csv")
    table2.to_csv(output_path + "Table_" + file_label + "_subjects_by_clusters_n" + str(ncluster) + "_cat.csv")

def clustering (data, ncluster):

    # Normalize
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    # Cluster with KMeans
    kmeans = KMeans(n_clusters=ncluster, random_state=42)
    labels = kmeans.fit_predict(scaled_data)
    data['cluster'] = kmeans.fit_predict(scaled_data)

    # Melt the DataFrame into long-form
    data_out = data.melt(id_vars='cluster', var_name='feature', value_name='value')

    return data_out, labels

def cluster_check(data):
    # Normalize
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    results = []

    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_data)
        results.append({
            'k': k,
            'inertia': km.inertia_,
            'silhouette': silhouette_score(scaled_data, labels),
            'calinski_harabasz': calinski_harabasz_score(scaled_data, labels),
            'davies_bouldin': davies_bouldin_score(scaled_data, labels)})

    cluster_metrics = pd.DataFrame(results)
    print(cluster_metrics)

    return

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

def get_demo_by_group (nclusters, demodata, subject_clusters):
    #for ONDRI data
    subject_clusters = subject_clusters.rename(columns={'GROUP': 'CLUSTER'})

    #add column to subejct clusters from demodata
    # 1 - only keep subject ids that match subj_cluster ids
    #rename subejct_clusters subject column to SUBJECT to match
    subject_clusters.rename(columns={'SUBJECT': 'subject'}, inplace=True)
    merged = subject_clusters.merge(demodata[['subject', 'COHORT', 'AGE', 'SEX', 'EMPLOY_STATUS', 'MRTL_STATUS']], on='subject', how='left')

    ct = pd.crosstab(merged['CLUSTER'], merged['COHORT'])
    pct = pd.crosstab(merged['CLUSTER'], merged['COHORT'], normalize='columns')
    result = ct.astype(str) + " (" + (pct * 100).round(1).astype(str) + "%)"
    print (result)

    merged['MRTL_STATUS'] = merged['MRTL_STATUS'].apply(
        lambda x: 'Married/DP' if x == 'Married' or x == 'Domestic Partnership' else 'Other')
    merged['EMPLOY_STATUS'] = merged['EMPLOY_STATUS'].apply(lambda x: 'Working' if x == 'Working now' else 'Other')

    group_counts = merged.groupby('CLUSTER')['COHORT'].value_counts().unstack()
    print(group_counts)
    sex_counts = merged.groupby('CLUSTER')['SEX'].value_counts().unstack()
    print(sex_counts)
    work_counts = merged.groupby('CLUSTER')['EMPLOY_STATUS'].value_counts().unstack()
    print(work_counts)
    cohort_counts = merged.groupby('CLUSTER')['COHORT'].value_counts().unstack()
    print(cohort_counts)

    # Table 1
    cont_vars = ['AGE']
    categ_vars = ['SEX', 'COHORT', 'EMPLOY_STATUS']

    categ_table = pd.DataFrame()
    cont_table = pd.DataFrame()
    for i in range(nclusters):
            cluster = merged[merged['CLUSTER'] == i]
            print('Cluster ' + str(i) + ' - n: ' + str(len(cluster)))

            categ, cont = create_table(cluster, cont_vars, categ_vars)

            categ_table = pd.concat([categ_table, categ], ignore_index=True)
            cont_table = pd.concat([cont_table, cont], ignore_index=True)
            print('pause')

    return categ_table, cont_table

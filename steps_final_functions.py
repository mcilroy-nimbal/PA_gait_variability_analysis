import pandas as pd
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


def create_bin_files(time_window, study, root, nimbal_drive, paper_path, master_subj_list,
                             bin_list_steps, bin_width_time):

    # check - but use this one - \prd\nimbalwear\OND09
    if study == 'OND09':
        path1 = root + '\\nimbalwear\\OND09\\analytics\\'
    elif study == 'SA-PRO1':
        path1 = root + '\\nimbalwear\\SA-PR01-022\\data\\'
    else:
        breakpoint()

    #log_out_path = nimbal_drive + paper_path + 'Log_files\\'
    summary_path = nimbal_drive + paper_path + 'Created_data\\bout_bins\\daily_values\\'

    nw_path = 'nonwear\\daily_cropped\\'
    bout_path = 'gait\\bouts\\'
    step_path = 'gait\\steps\\'
    daily_path = 'gait\\daily\\'
    sptw_path = 'sleep\\sptw\\'

    # PART A - loop and do bin counts

    # create header
    bin = []
    for k in range(len(bin_list_steps)):
        new = f'{'<'}_{bin_list_steps[k]}'
        bin.append(new)
    last = '>_' + str(bin_list_steps[len(bin_list_steps) - 1])
    bin.append(last)
    part1 = ['n_' + item for item in bin]
    bin_list_steps_header = part1
    part2 = ['strides_' + item for item in bin]
    bin_list_steps_header.extend(part2)

    bin = []
    for k in range(len(bin_width_time)):
        new = f'{'<'}_{bin_width_time[k]}'
        bin.append(new)
    last = '>_' + str(bin_width_time[len(bin_width_time) - 1])
    bin.append(last)
    part1 = ['n_' + item for item in bin]
    bin_width_time_header = part1
    part2 = ['strides_' + item for item in bin]
    bin_width_time_header.extend(part2)

    basic = ['subj', 'visit', 'date', 'wear', 'group', 'window', 'total_steps', 'window_total_strides', 'window_not_bouted_strides']
    steps_header = basic + bin_list_steps_header
    width_header = basic + bin_width_time_header

    # create blank panda dataframe for summary data
    steps_summary = pd.DataFrame(columns=steps_header)
    width_summary = pd.DataFrame(columns=width_header)

    # TODO fix the walking at night/sleep calculation

    for j, subject in enumerate(master_subj_list):
        visit = '01'
        print('Subject: ' + subject)

        # get step data for subject
        try:
            steps = pd.read_csv(path1 + step_path + subject + '_' + visit + '_GAIT_STEPS.csv')
        except:
            continue
        try:
            bouts = pd.read_csv(path1 + bout_path + subject + '_' + visit + '_GAIT_BOUTS.csv')
        except:
            bouts = None
        try:
            daily = pd.read_csv(path1 + daily_path + subject + '_' + visit + '_GAIT_DAILY.csv')
        except:
            continue
        try:
            sleep_file = path1 + sptw_path + subject + '_' + visit + '_SPTW.csv'
            sleep = pd.read_csv(sleep_file)
            found_sleep = True
        except:
            found_sleep = False
        try:
            temp = path1 + nw_path + subject + '*_NONWEAR_DAILY.csv'
            match = glob.glob(temp)
            ankle_nw = [file for file in match if 'Ankle' in file]
            file = ankle_nw[0]
            nw_data = pd.read_csv(file)
        except:
            continue

        # drop duplicate columns from daily before merge with NW
        daily.drop(['study_code', 'subject_id', 'coll_id', 'date', ], axis=1, inplace=True)

        # combine nonwear and daily steps by day_num
        merged_daily = pd.merge(nw_data, daily, on='day_num')

        # remove days that are only partial (nwear <70000?)
        # minimimum of 20 hours of wear time
        merged_daily = merged_daily[merged_daily['wear'] > 72000]  # 86400 secs in 24 hours
        merged_daily['date'] = pd.to_datetime(merged_daily['date'])
        merged_daily['date'] = merged_daily['date'].dt.date

        ###############################################################
        # creates bins
        steps_summary, width_summary = steps_by_day(time_window, steps_summary, steps, bin_list_steps, width_summary,
                                                    bouts, bin_width_time, merged_daily, sleep, found_sleep, subject, visit, group='all')

    # write bins file summary
    steps_summary.to_csv(summary_path + study + '_' + time_window + '_bout_steps_daily_bins_with_unbouted.csv', index=False)
    width_summary.to_csv(summary_path + study + '_' + time_window + '_bout_width_daily_bins_with_unbouted.csv', index=False)

    print('done')
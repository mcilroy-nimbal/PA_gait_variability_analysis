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

def _2wayanova(df, f_within, f_between, var):

    # =====================================================
    # RESULT STORAGE
    # =====================================================
    model_results = []
    descriptive_results = []
    posthoc_results = []

    # =====================================================
    # ANALYSIS LOOP
    # =====================================================
    for dv in var:

        print(f'Analyzing {dv}')
        model_df = df[['subject', f_between, f_within, dv]].dropna(subset=[dv])

        # =================================================
        # MIXED MODEL
        # =================================================
        try:
            model = mixedlm(f"{dv} ~ C({f_within}) * C({f_between})", data=model_df, groups=model_df["subject"])
            result = model.fit()

            coef_table = pd.DataFrame({'Effect': result.params.index, 'Estimate': result.params.values, 'SE': result.bse.values,
                                        'Statistic': result.tvalues.values, 'Pvalue': result.pvalues.values})
            coef_table['Variable'] = dv
            model_results.append(coef_table)

        except Exception as e:
            print(f'Model failed for {dv}: {e}')

        # =================================================
        # DESCRIPTIVE STATISTICS
        # =================================================

        desc = (model_df.groupby(['COHORT', 'period'])[dv].agg(Mean='mean', SD='std', N='count').reset_index())
        desc['Variable'] = dv
        descriptive_results.append(desc)

        # =================================================
        # PERIOD POST-HOCS
        # =================================================
        try:
            period_posthoc = pg.pairwise_tests(data=model_df, dv=dv, within='period', subject='subj', padjust='holm')

            period_posthoc['Variable'] = dv
            period_posthoc['ComparisonType'] = 'Period'
            posthoc_results.append(period_posthoc)

        except Exception as e:
            print(f'Period posthoc failed: {dv}')
            print(e)

        # =================================================
        # COHORT POST-HOCS
        # =================================================
        try:
            for curr_period in model_df['period'].dropna().unique():
                temp = model_df[model_df['period'] == curr_period]
                cohorts = temp['COHORT'].dropna().unique()
                if len(cohorts) < 2:
                    continue

                cohort_posthoc = pg.pairwise_tests(data=temp, dv=dv, between='COHORT', padjust='holm')

                cohort_posthoc['Variable'] = dv
                cohort_posthoc['Period'] = curr_period
                cohort_posthoc['ComparisonType'] = 'Cohort'
                posthoc_results.append(cohort_posthoc)

        except Exception as e:
            print(f'Cohort posthoc failed: {dv}')
            print(e)

    return model_results, descriptive_results, posthoc_results

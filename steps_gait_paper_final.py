'''
This code is for the analysis of stepping / gait for K Vanooteghems paper on step acucmaltion - submitted Dec 2026

Includes data from ONDRI (all subjects/cohorts)

This code uses functions from the various Python files in this project

Structure:
1 - Subject selection  (this is based on the n=245 - clean data determiend from the HANNDS protocol paper)
2 - Read in STEPS, GAIT BOUT, NON_WEAR, SLEEP files
3 - Select only subjects with 7 24-hour collections and a mini=nium of 20 hours each day (n= XXX)
3 - Create step count and bout characteristics files
    - step 1 - Mask-out Non-wear windows (if needed)
    Loop through each day:
        - step 2 - Mask by each day

        - step 3 - Each day mask-out sleep window and 10-10 window

                - Calculate for each day - total steps, wake totals, 10-10 windows  - Note any subject with no sleep put NA in wake totals
                - Write to TOTALS file a row for each subject and each day  (overall totals calcualted by summing across days)

        - step 4 - For each method (24 hour, Wake, 10-10) and for each day determine step counts by bout length by duration
                - Unbouted, 5-10, 10-20, 20-30 ......
                - Write to BOUTS file a row for each subject and each day  (overall totals calcualted by summing across days)

'''
import pandas as pd
import glob
import os
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, time
from steps_final_functions import (read_demo_ondri_data, create_table, build_table, steps_in_bouts, _2wayanova,
                                   _1wayanova, mean_vs_median, calc_night_steps, paper_results_fig2, paper_results_fig3,
                                   paper_fig4_cumulative_bouts, gini_index, tabulate_by_cohort, correlations,
                                   paper_results_fig5, cluster_analysis)
from Gait_bout_basic_anal_graphs import (calc_basic_stride_bouts_stats, bouts_SML)
import numpy as np
import seaborn as sns
import datetime
import openpyxl
import warnings
warnings.filterwarnings("ignore")


#if subejcts have aleady been sleetced then can read in the selected fiel and proceed to processing
subjects_selected = True
bouts_file_created = True

#------------------------------------------------------------------------------------'
#                 SET-UP
#------------------------------------------------------------------------------------
#set up file paths
study = 'OND09'
root = 'W:'
nimbal_drive ='O:'

#location to write files/figure and stats
paper_path = '\\Papers_NEW_April9\\In_progress\\Karen_Step_Accumulation_1\\'

#location of demographic file
demo_path = '\\Papers_NEW_April9\\Shared_Common_data\\OND09\\'

#location of Nimbal wear output data
if study == 'OND09':
    path1 = root + '\\nimbalwear\\OND09\\analytics\\'
elif study == 'SA-PRO1':
    path1 = root + '\\nimbalwear\\SA-PR01-022\\data\\'
else:
    breakpoint()
nw_path = path1 + 'nonwear\\daily_cropped\\'
nw_bouts_path = path1 + 'nonwear\\bouts_cropped\\'
bout_path = path1 + 'gait\\bouts\\'
step_path = path1 + 'gait\\steps\\'
daily_path = path1 + 'gait\\daily\\'
sleep_path = path1 + 'sleep\\sptw\\'
output_path = "O:\\" + paper_path + 'Final_tables_figures\\'

#Gait bout bins Unboyted, up to 5, 5-10, 10-30, 30-60, 60-180, 160-600, >600)
bin_width_time = [5, 10, 30, 60, 180, 600]

#min and max # days to include
min_days = 7
max_days = 7



if subjects_selected:
    # Read subject list
    fpath = nimbal_drive + paper_path + "Final_tables_figures\\data_files\\Subject_list_and_demo_n191.csv"
    selected = pd.read_csv(fpath)
    print('Subject list read from ' + fpath)

else:
    #------------------------------------------------------------------------------------
    #                SELECT SUBJECTS
    #------------------------------------------------------------------------------------

    #Read in the Demographic file and check total number
    path = nimbal_drive + demo_path
    subject_data = read_demo_ondri_data(path)
    #subject_cohort = demodata[['SUBJECT','COHORT','AGE']]
    counts = subject_data.groupby("COHORT").size().reset_index(name="n")
    print('\nTotal # subjects in starting list: \t' + str(len(subject_data)) + '\n')

    #select only those in cohorts of interest, and over 49 years
    group_name = ['Community Dwelling', 'PD', 'AD/MCI', 'CVD']
    over40 = subject_data[subject_data["AGE"] > 49]
    selected = over40[subject_data["COHORT"].isin(group_name)]

    #special rule - subject OND09_SBH0202 is in wheel chair - so remove for this analysis
    #TODO: check removal a specific subejct by id number
    selected = selected[selected['SUBJECT'] != 'OND09_SBH0202']
    selected = selected.reset_index(drop=True)
    print('\nTotal # subjects in all target groups list: \t' + str(len(selected)) + '\n')
    counts = selected.groupby("COHORT").size().reset_index(name="n")
    print(counts)

    ########################################################
    # loop through each eligible subject heck for Min days and min hour and ankle sensor
    subjs_to_drop = []
    for i, subject in enumerate(selected['SUBJECT']):
         #first find the Ankle, Wrist and other nonwear
         temp = nw_path + subject + '*_NONWEAR_DAILY.csv'
         match = glob.glob(temp)
         ankle_list = [file for file in match if 'Ankle' in file]
         #wrist_list = [file for file in match if 'Wrist' in file]
         # chest_list = [file for file in match if 'Chest' in file]

         #check number of ankle files
         if len(ankle_list) < 1:
             print ('File: ' + subject + ' no ankle nonwear file' +'\n')
             subjs_to_drop.append(i)

         #found a file and now check to see if enough days and wear time
         else:
             nw_data = pd.read_csv(ankle_list[0])
             # minimimum of 20 hours of wear time - drop days tat are less than minium of 72000 secs (20 hours)
             nw_data = nw_data[nw_data['wear'] >= 72000]
             if len(nw_data) < 7:
                 print('File: ' + subject + ' less than 7 days ' + '\n')
                 subjs_to_drop.append(i)

    #drop subjs that do not meet criteria
    selected = selected.drop(subjs_to_drop)
    selected = selected.reset_index(drop=True)
    print('\nTotal # subjects in after screening for min days/hours: \t' + str(len(selected)) + '\n')
    counts = selected.groupby("COHORT").size().reset_index(name="n")
    print(counts)

    #rename column head to match steps files
    selected = selected.rename(columns={"SUBJECT": "subject"})
    #Write subject list
    fpath = nimbal_drive + paper_path+"Final_tables_figures\\Subject_list_and_demo_n191.csv"
    selected.to_csv(fpath, index=False)
    print ('Subject list saved to ' + fpath)

    table1 = build_table(selected,['AGE'], ['SEX','COHORT', 'MRTL_STATUS','EMPLOY_STATUS', 'LIVING_CIRCUM'], cohort_col='COHORT')
    table1.loc[table1['variable'].duplicated(),'variable'] = ''
    fpath = nimbal_drive + paper_path+"Final_tables_figures\\Table1_demographic.xlsx"
    #Write table to file
    table1.to_excel(fpath, index=False)
    print ('Table saved to ' + fpath)



#----------------------------------------------------------------------------------
#  CRETAE STEPS BY BOUT file Loop through each subject reading in STEPS, GAIT, NONWEAR, SLEEP files
#----------------------------------------------------------------------------------
#--------------------------------------------------------------
# OUTPUT FORMAT - # strides
# SUBJ, Period (All,1010,Wake), DAY, DofWeek, Wear time, Total, Unbouted, Bouted, 0-5, 5-10, 10-30, 30-60, 60-180,180-600, >600]
#--------------------------------------------------------------

if bouts_file_created:
    # Read bouts file
    print ('reading steps bout list')
    steps_summary_output = pd.read_csv(output_path + 'data_files\\steps_bouts_all.csv')
else:

    steps_summary_output = pd.DataFrame(columns=["subject", "period", "coll_hours", "day", "day_of_week", "wear_time", "total_daily", "total", "unbouted", "0-5s","5-10s", "10-30s", "30-60s", "60-180s", "180-600s", ">600s"])

    for j, subject in enumerate(selected['subject']):
        visit = '01'
        print('\n\nSubject: ' + subject)

        # Read all data for the subject
        steps = pd.read_csv(step_path + subject + '_' + visit + '_GAIT_STEPS.csv')
        print ('Steps file length:' +str(len(steps)))
        bouts = pd.read_csv(bout_path + subject + '_' + visit + '_GAIT_BOUTS.csv')
        print('gait bouts file length:' + str(len(bouts)))
        daily = pd.read_csv(daily_path + subject + '_' + visit + '_GAIT_DAILY.csv')
        print('Daily gait file length:' + str(len(daily)))
        try:
            sleep = pd.read_csv(sleep_path + subject + '_' + visit + '_SPTW.csv')
        except FileNotFoundError:
            print(f'Sleep file not found for {subject} {visit}')
            sleep = pd.DataFrame()  # empty dataframe
        print('Sleep file length: ' + str(len(sleep)))

        # study_code,subject_id,coll_id,device_type,device_location,accel_std_thresh_mg,low_temperature_cutoff,high_temperature_cutoff,temp_dec_roc,temp_inc_roc,id,event,start_time,end_time,
        # OND09,SBH0001, 01, AXV6, RAnkle, 9,23,31.5 - 0.3, 0.05, 3, wear, 01: 58.4, 01: 08.8
        temp = nw_bouts_path + subject + '*_NONWEAR.csv'
        match = glob.glob(temp)
        nw_bouts_list = [file for file in match if 'ankle'.casefold() in file.casefold()]
        nw_bouts = pd.read_csv(nw_bouts_list[0])
        print('Nonwear bouts file length:' + str(len(nw_bouts)))

        temp = nw_path + subject + '*_NONWEAR_DAILY.csv'
        match = glob.glob(temp)
        ankle_nw = [file for file in match if 'Ankle' in file]
        file = ankle_nw[0]
        nw_daily = pd.read_csv(file)
        #print('Non-wear length:' + str(len(nw_daily)))

        # drop duplicate columns from daily before merge with NW
        daily.drop(['study_code', 'subject_id', 'coll_id', 'date', ], axis=1, inplace=True)
        # combine nonwear and daily steps by day_num
        merged_daily = pd.merge(nw_daily, daily, on='day_num')

        # remove days that are only partial (nwear <70000?)
        # minimimum of 20 hours of wear time
        merged_daily = merged_daily[merged_daily['wear'] > 72000]  # 86400 secs in 24 hours
        merged_daily['date'] = pd.to_datetime(merged_daily['date'])
        merged_daily['date'] = merged_daily['date'].dt.date
        # remove days that are greate than Max days (we ahave already onyl included ths with MIN
        #keep only the first 7 days
        merged_daily = merged_daily.head(7)

        period_list = ['24hr','1010', 'Wake']
        #--------------------------------------------------------------
        # OUTPUT FORMAT - # strides
        # SUBJ, Period (All,1010,Wake), DAY, DofWeek, Wear time, Total, Unbouted, Bouted, 0-5, 5-10, 10-30, 30-60, 60-180,180-600, >600]
        #--------------------------------------------------------------

        #--------------------------------------------------------------
        # mask by period
        #--------------------------------------------------------------
        #mask out non-wear bouts to start
        mask = pd.Series(False, index=steps.index)
        for _, bout in nw_bouts.iterrows():
            mask |= steps['step_time'].between(bout['start_time'], bout['end_time'])
        steps_filtered = steps[~mask]

        #mask out other when appropriate - eg cycling, prone

        for i,period in enumerate(period_list):
            print ('\nPeriod: ' + period, end = '  ')

            for i, row in merged_daily.iterrows():
                print('Day: ' + str(i), end='  ')
                wear = row['wear']
                curr_day = row['date']
                day_of_week = curr_day.strftime("%A")
                daily_total_steps = row['total_steps']

                # STEPS *********************
                steps['date'] = pd.to_datetime(steps['step_time']).dt.date
                steps_all = steps[steps['date'] == curr_day]
                steps_all = steps_all.reset_index(drop=True)
                steps_all['step_time'] = pd.to_datetime(steps_all['step_time'])

                # BOUTS **********************
                bouts['date'] = pd.to_datetime(bouts['start_time']).dt.date
                bouts['start_time'] = pd.to_datetime(bouts['start_time'])
                bouts['end_time'] = pd.to_datetime(bouts['end_time'])
                bouts_all = bouts[bouts['date'] == curr_day]

                if period == '24hr':
                    #################################################
                    # 24 hour steps
                    total_steps = len(steps_all)
                    temp = steps_all[steps_all['gait_bout_num'] == 0]
                    total_steps_unbouted = len(temp)
                    steps_df = steps_all
                    bouts_df = bouts_all
                    coll_hours = 24

                elif period == '1010':
                    ################################################
                    # 10 AM to 10 PM steps
                    # mask data
                    tenAM = datetime.datetime.combine(curr_day, time(10, 0))
                    tenPM = datetime.datetime.combine(curr_day, time(22, 0))

                    steps_df = steps_all[(steps_all['step_time'] > tenAM) & (steps_all['step_time'] <= tenPM)]
                    total_steps = len(steps_df)
                    temp = steps_df[steps_df['gait_bout_num'] == 0]
                    total_steps_unbouted = len(temp)
                    bouts_df = bouts_all[((bouts_all['start_time'] >= tenAM) & (bouts_all['end_time'] <= tenPM))]
                    coll_hours = 12

                elif period == 'Wake':
                    ################################################
                    # wake_time to bed_time
                    if len(sleep) > 0:
                        sleep['date'] = pd.to_datetime(sleep['start_time']).dt.date
                        sleep['start_time'] = pd.to_datetime(sleep['start_time'])
                        sleep['end_time'] = pd.to_datetime(sleep['end_time'])
                        sleep = sleep[sleep['overnight']]

                        mask = ((sleep['start_time'].dt.date == curr_day) | (sleep['end_time'].dt.date == curr_day))

                        # Latest start_time after noon ON curr_day
                        bed_time = (sleep.loc[(sleep['start_time'].dt.date == curr_day) & (
                                    sleep['start_time'].dt.hour >= 12), 'start_time'].max())
                        # Latest end_time before noon ON curr_day
                        wake_time = (sleep.loc[(sleep['end_time'].dt.date == curr_day) & (
                                    sleep['end_time'].dt.hour < 12), 'end_time'].max())

                        if pd.isna(wake_time):
                            wake_time = datetime.datetime.combine(curr_day, time(0, 1))
                        if pd.isna(bed_time):
                            bed_time = datetime.datetime.combine(curr_day, time(23, 59))

                        #mask data
                        steps_df = steps_all[(steps_all['step_time'] < bed_time) & (steps_all['step_time'] > wake_time)]
                        total_steps = len(steps_df)
                        temp = steps_df[steps_df['gait_bout_num'] == 0]
                        total_steps_unbouted = len(temp)
                        bouts_df = bouts_all[((bouts_all['start_time'] < bed_time) & (bouts_all['end_time'] > wake_time))]
                        coll_hours = round(((bed_time - wake_time).total_seconds() / 3600),1)
                        #print('Wake time: ', wake_time, '   Bed_time', bed_time, ' Duration: ', coll_hours)

                if period == "Wake" and len(sleep) < 1:
                    new_row = [subject, period, *['None']*14]
                    print (new_row)
                else:
                    bin_width_count, bin_width_sum = steps_in_bouts(bouts_df, bin_width_time)
                    #convert
                    bin_width_sum = [int(x) for x in bin_width_sum]

                    #data row
                    #subject, period, curr_day, DofWeek, wear, totals_steps_daily, total_steps_summed, total_unbouted, 0-5, 5-10, 10-30, 30-60, 60-180,180-600, >600]
                    new_row = [subject, period, coll_hours, str(curr_day), day_of_week, wear, daily_total_steps, total_steps, total_steps_unbouted, *bin_width_sum]

                #APPEND row
                steps_summary_output.loc[len(steps_summary_output)] = new_row

    #write file to
    print('Saving output file')
    steps_summary_output.to_csv(output_path+ 'steps_bouts_all.csv', index=False)



#---------------------------------------------------------------------
# part 1 - differences in period 24HR, 1010, wake
# compare totals, bouted and unbouted (medians across subetss)
#---------------------------------------------------------------------
mean_vs_median = False
period_analysis = False
bout_analysis = False
bout_cummulative_gini = False
_30sec_bout_analysis = False
bouts_SML = False
cluster_SML = True
stride_time = False

if mean_vs_median:
    #compare median and mean for total
    # use 24 hrs only
    #no data here is referred to in paper - just backgroudn and maybe suplementary
    df = steps_summary_output[steps_summary_output['period'] == "24hr"]

    fig = mean_vs_median(df, 'total', ['subject'], note = '24hr only')
    fig.savefig( output_path+ "Figure_S1_mean_vs_median_total.png", dpi=300, bbox_inches="tight")
    plt.close(fig)    # good practice if generating many figures

    fig = mean_vs_median(df, 'total_daily', ['subject'], note = '24hr only')
    fig.savefig( output_path+ "Figure_S1_mean_vs_median_total_daily.png", dpi=300, bbox_inches="tight")
    plt.close(fig)    # good practice if generating many figures

if period_analysis:

    #These stats are for the comparison of difference in COHORTS and PERIDOS on step totals
    # there is no graph for this section of the paper - Just table 2
    #also creates TABLE 2 - mdeain and stadna error for coll_hours, total daily, nighttime,  total - by cohort

    file_label = 'A_period_analysis_'

    central = 'mean'    #use means here becasue inetersted in totals ratehr than express the central tendency??
    variance = 'sem'

    median_df = (steps_summary_output.groupby(["subject", "period"])[["coll_hours", "total_daily", "total", "wear_time", "unbouted"]].median().reset_index())
    print(median_df.groupby('period').size())

    median = median_df.merge(selected[['subject', 'COHORT', 'AGE']], on='subject', how='left')
    median2 = median[median['subject'] != 'SBH0003'].reset_index(drop=True)

    anova_df, stats_df, posthoc_df = _2wayanova(median2, f_within='period', f_between='COHORT',central=central, variance=variance, dep_var=['total_daily','total', 'wear_time'])
    anova_df.to_csv(output_path+"stats_files\\"+file_label+"median_anova_period_cohort.csv", float_format='%.4f')
    stats_df.to_csv(output_path+"stats_files\\"+file_label+"median_stats_period_cohort.csv", float_format='%.2f')
    posthoc_df.to_csv(output_path+"stats_files\\"+file_label+"median_posthoc_period_cohort.csv",float_format='%.4f')

    median2 = calc_night_steps(median2[['subject', 'COHORT', 'period', 'total']])
    anova_df, stats_df, posthoc_df = _2wayanova(median2, f_within='period', f_between='COHORT', central=central, variance=variance, dep_var=['total'])
    anova_df.to_csv(output_path + "stats_files\\"+file_label+"median_anova_period_night.csv", float_format='%.4f')
    stats_df.to_csv(output_path + "stats_files\\"+file_label+"median_stats_period_night.csv", float_format='%.2f')
    posthoc_df.to_csv(output_path + "stats_files\\"+file_label+"median_posthoc_period_night.csv", float_format='%.4f')

    #calcualte gand means for wear as percentage of full week - only use 24 hr period
    #number of secodns in 7 days - 604,800
    #add wear_time for each subejct and then calcualte percentgae for each subject
    df = steps_summary_output[steps_summary_output['period'] == "24hr"]
    summary = (df.groupby("subject", as_index=False).agg(total_wear_time=("wear_time", "sum")))
    summary = summary.merge(selected[['subject', 'COHORT', 'AGE']])
    summary["wear_pct"] = 100 * summary["total_wear_time"] / 604800
    cohort_summary = (summary.groupby("COHORT").agg(N=("wear_pct", "count"), Mean=("wear_pct", "mean"), STD=("wear_pct", "std")).reset_index())
    cohort_summary["SEM"] = (cohort_summary["STD"] / np.sqrt(cohort_summary["N"]))
    cohort_summary.to_csv(output_path+"data_files\\"+file_label+"wear_percent_24hr_by_cohort.csv",float_format='%.4f')

if bout_analysis:
    #this section analysis differences in volumes based on BIN length and COHORTS  - run this analysis for both MEAN and for COV
    #tehre are Figures that get creeated here
    # Figure of voluem of steppign by bouts and for COHORTS  - has both totals and percentages
    #Figure of COV for the inter-day analysis

    file_label ="B_bout_analysis_"

    df = steps_summary_output[steps_summary_output['period'] == "24hr"]
    bout_list = ["0-5s", "5-10s", "10-30s","30-60s", "60-180s", "180-600s", ">600s"]
    df['all_bouted'] = df[bout_list].sum(axis=1)
    df['unbouted_pct'] = 100 * df['unbouted']/df['total']

    for bout_name in bout_list:
        df[bout_name+'_pct'] = 100 * df[bout_name]/df['total']

    var_list = ["total","unbouted", "unbouted_pct", "all_bouted",
                "0-5s", "5-10s", "10-30s","30-60s", "60-180s", "180-600s", ">600s",
                "0-5s_pct", "5-10s_pct", "10-30s_pct", "30-60s_pct", "60-180s_pct", "180-600s_pct", ">600s_pct"]
    summary = (df.groupby("subject")[var_list].agg(["sum","mean", "std"]).reset_index())
    summary.columns = [f"{col[0]}_{col[1]}"for col in summary.columns]

    #plot Figure 2 of results (no stats needed here) - saccter plot of unbouted and boute and total - NO COHORT
    paper_results_fig2(summary, output_path, file_label)

    #Get COHORT backinto the file
    summary = summary.rename(columns={"subject_": "subject"})
    summary = summary.merge(selected[["subject", "COHORT"]],on="subject",how="left")

    #run this next fucntion for 3 variaitons - mean steps, percentage total and inter-day variation CV
    var_list = ['mean','percent', 'CV']
    for idx, var1 in enumerate(var_list):

        if var1 == 'mean':
            temp = pd.DataFrame({'subject': summary['subject'],'COHORT': summary['COHORT'],'Unbouted': summary['unbouted_mean']})
            for var in bout_list:
                temp[f'{var}_cv'] = summary[f'{var}_mean']

        elif var1 == 'percent':
            temp = pd.DataFrame({'subject': summary['subject'], 'COHORT': summary['COHORT'], 'Unbouted': summary['unbouted_pct_mean']})
            for var in bout_list:
                temp[f'{var}_cv'] = summary[f'{var}_pct_mean']

        else:
            temp = pd.DataFrame({'subject': summary['subject'], 'COHORT': summary['COHORT'], 'Unbouted': (100 * summary['unbouted_std'] / summary['unbouted_mean'])})
            for var in bout_list:
                temp[f'{var}_cv'] = (100 * summary[f'{var}_std'] / summary[f'{var}_mean'])

        long_df = temp.melt(id_vars=['subject', 'COHORT'], var_name='BoutLength', value_name='MeanValue')
        anova_df, stats_df, posthoc_df = _2wayanova(long_df, f_within='BoutLength', f_between='COHORT', central="mean",
                                                   variance="std", dep_var=['MeanValue'])
        anova_df.to_csv(output_path + "stats_files\\"+file_label+"mean_anova_"+var1+"_steps_bouts_by_cohort.csv", float_format='%.4f')
        stats_df.to_csv(output_path + "stats_files\\"+file_label+"mean_stats_"+var1+"_steps_bouts_by_cohort.csv", float_format='%.2f')
        posthoc_df.to_csv(output_path + "stats_files\\"+file_label+"mean_posthoc_"+var1+"_steps_bouts_by_cohort.csv", float_format='%.4f')

        #keep only unbouted and the bin list
        paper_results_fig3(temp, var1, bout_list, output_path, file_label)

if bout_cummulative_gini:
    file_label = "Bout_gini_cumulative_"
    visit = '01'
    all_bouts = []
    subj_data = []
    gini_plus_df = pd.DataFrame(columns=['Subject','Cohort','30sec_prob', 'n_gini', 'alpha', 'gini', 'xmin', 'sigma'])

    for j, subject in enumerate(selected['subject']):

        cohort = selected.loc[selected['subject'] == subject, 'COHORT'].iloc[0]
        steps = pd.read_csv(step_path + subject + '_' + visit + '_GAIT_STEPS.csv')
        print('Steps file length:' + str(len(steps)))
        bouts = pd.read_csv(bout_path + subject + '_' + visit + '_GAIT_BOUTS.csv')
        print('gait bouts file length:' + str(len(bouts)))

        # BOUTS **********************
        bouts['date'] = pd.to_datetime(bouts['start_time']).dt.date
        bouts['start_time'] = pd.to_datetime(bouts['start_time'])
        bouts['end_time'] = pd.to_datetime(bouts['end_time'])
        bouts['duration'] = (bouts['end_time'] - bouts['start_time']).dt.total_seconds()

        # gini on all bout data for a person
        n, fit, alpha, gini, xmin, sigma = gini_index(bouts)

        # find the % accoutn for by 30 sec for each subject separateley
        # proportion of values <= 30
        prop_leq_30 = 100 * np.mean(bouts['duration'] <= 30)

        #create data frame that contains sumamry measures of bouts by person and cohort
        #select [subject,COHORT] prop_leq_30, gini,
        new_row = [subject, cohort, prop_leq_30, n, alpha, gini, xmin, sigma]
        gini_plus_df.loc[len(gini_plus_df)] = new_row

        # combine the pd dataframe each loop for plotting
        subj_data.append(prop_leq_30)
        all_bouts.append(bouts['duration'])

    paper_fig4_cumulative_bouts(all_bouts, subj_data, output_path, file_label)

    var_list = ['30sec_prob', 'n_gini', 'alpha', 'gini', 'xmin', 'sigma']
    gini_table = tabulate_by_cohort(gini_plus_df, var_list)
    gini_table.to_csv(output_path + "stats_files\\" + file_label + "by_cohort.csv", float_format='%.4f')

if bouts_SML:

    file_label = "bouts_SML_"

    sml_df = steps_summary_output[steps_summary_output['period'] == "24hr"]
    sml_df["short"] = sml_df[["0-5s", "5-10s", "10-30s"]].sum(axis=1)
    sml_df["medium"] = sml_df[["30-60s", "60-180s"]].sum(axis=1)
    sml_df["long"] = sml_df[["180-600s", ">600s"]].sum(axis=1)
    sml_df["short_pct"] = 100 * sml_df["short"]/sml_df["total"]
    sml_df["medium_pct"] = 100 * sml_df["medium"] / sml_df["total"]
    sml_df["long_pct"] = 100 * sml_df["long"] / sml_df["total"]
    sml_df["unbouted_pct"] = 100 * sml_df["unbouted"] / sml_df["total"]

    summary = (sml_df.groupby("subject")[["unbouted", "short", "medium", "long", "unbouted_pct", "short_pct", "medium_pct", "long_pct"]].agg(["count", "mean", "std"]).reset_index())
    summary.columns = [f"{col[0]}_{col[1]}" for col in summary.columns]
    summary['Cohort'] = summary['subject_'].map(selected.set_index('subject')['COHORT'])
    summary = summary.reset_index()

    #plot the cohort as line graph and standard deviation
    bout_list = ["unbouted", "short", "medium", "long"]
    var_list = ['mean', 'percent']
    for idx, var1 in enumerate(var_list):
        if var1 == 'mean':
            temp = pd.DataFrame({'subject': summary['subject_'], 'Cohort': summary['Cohort']})
            for var in bout_list:
                temp[f'{var}'] = summary[f'{var}_mean']
        elif var1 == 'percent':
            temp = pd.DataFrame({'subject': summary['subject_'], 'Cohort': summary['Cohort']})
            for var in bout_list:
                temp[f'{var}'] = summary[f'{var}_pct_mean']

        long_df = temp.melt(id_vars=['subject', 'Cohort'], var_name='BoutLength', value_name='MeanValue')
        anova_df, stats_df, posthoc_df = _2wayanova(long_df, f_within='BoutLength', f_between='Cohort', central="mean",
                                                variance="std", dep_var=['MeanValue'])
        anova_df.to_csv(output_path + "stats_files\\" + file_label + "mean_anova_" + var1 + "_steps_bouts_by_cohort.csv",
                    float_format='%.4f')
        stats_df.to_csv(output_path + "stats_files\\" + file_label + "mean_stats_" + var1 + "_steps_bouts_by_cohort.csv",
                    float_format='%.2f')
        posthoc_df.to_csv(output_path + "stats_files\\" + file_label + "mean_posthoc_" + var1 + "_steps_bouts_by_cohort.csv",
                    float_format='%.4f')

        # keep only unbouted and the SML
        paper_results_fig5(temp, var1, bout_list, output_path, file_label)

    #subject level averages (across days)
    #correlations matrix
    # Select the variables of interest
    cols = ["unbouted_mean", "short_mean", "medium_mean", "long_mean"]
    corr_df = correlations(summary, cols)
    corr_df.to_csv(output_path + "stats_files\\" + file_label + "corr_matrix.csv", float_format='%.4f', index=False)

    #Cohort averages tabulated
    var_list = ["short_mean", "medium_mean", "long_mean", "short_pct_mean", "medium_pct_mean", "long_pct_mean"]
    sml_table = tabulate_by_cohort(summary, var_list)
    sml_table.to_csv(output_path + "stats_files\\" + file_label + "by_cohort.csv", float_format='%.4f')


if cluster_SML:
    file_label = "clustering_SML_"

    sml_df = steps_summary_output[steps_summary_output['period'] == "24hr"]
    sml_df["short"] = sml_df[["0-5s", "5-10s", "10-30s"]].sum(axis=1)
    sml_df["medium"] = sml_df[["30-60s", "60-180s"]].sum(axis=1)
    sml_df["long"] = sml_df[["180-600s", ">600s"]].sum(axis=1)
    summary = (sml_df.groupby("subject")[
                   ["unbouted", "short", "medium", "long"]].agg(["count", "mean", "std"]).reset_index())
    summary.columns = [f"{col[0]}_{col[1]}" for col in summary.columns]
    summary['Cohort'] = summary['subject_'].map(selected.set_index('subject')['COHORT'])
    summary = summary.reset_index()
    cols = ["unbouted_mean", "short_mean", "medium_mean", "long_mean"]
    #Clusters SML
    ncluster = 3
    cluster_analysis(summary, cols, ncluster, output_path, file_label, selected)
    ncluster = 6
    cluster_analysis(summary, cols, ncluster, output_path, file_label, selected)


# Columns: "subject", "period", "coll_hours", "day", "day_of_week", "wear_time", "total_daily", "total", "unbouted", "0-5c","5-10s", "10-30s", "30-60s", "60-180s", "180-600s", ">600s"]
# Means, medians, std by subject first - within each period and across days

median_df = (steps_summary_output.groupby(["subject", "period"])[["coll_hours", "total_daily", "total", "unbouted"]].median().reset_index())
print(mean_df.groupby('period').size())
median = median_df.merge(selected[['subject', 'COHORT', 'AGE']], on='subject', how='left')

mean_df = (steps_summary_output.groupby(["subject", "period"])[["coll_hours", "total_daily", "total", "unbouted"]].mean().reset_index())
mean = mean_df.merge(selected[['subject', 'COHORT', 'AGE']], on='subject', how='left')

# Repeated ANOVA test period differences on total unilateral steps
#remove SBH_0003 - missing sleep data
median2 = median[median['subject'] != 'SBH0003'].reset_index(drop=True)
anova_df, stats_df, posthoc_df = _2wayanova(median2, f_within = 'period', f_between = 'COHORT', var = ['total'])
anova_df.to_csv(output_path+"median_anova_period_cohort.csv", float_format='%.4f')
stats_df.to_csv(output_path+"median_stats_period_cohort.csv", float_format='%.2f')
posthoc_df.to_csv(output_path+"median_posthoc_period_cohort.csv",float_format='%.4f')

mean2 = mean[mean['subject'] != 'SBH0003'].reset_index(drop=True)
anova_df, stats, posthoc = _2wayanova(mean2, f_within = 'period', f_between = 'COHORT', var = ['total'])
anova_df.to_csv(output_path+"mean_anova_period_cohort.csv", float_format='%.4f')
stats_df.to_csv(output_path+"mean_stats_period_cohort.csv", float_format='%.2f')
posthoc_df.to_csv(output_path+"mean_posthoc_period_cohort.csv",float_format='%.4f')

# One way anova on collection time for WAKE only across COHORTS
#slected only wake period from the mean and median dataframes
median2 = median[median['period'] == 'Wake']
#remove SBH_0003 - missing sleep data
median2 = median2[median2['subject'] != 'SBH0003'].reset_index(drop=True)
anova_df, stats_df, posthoc_df = _1wayanova(median2, factor = 'COHORT', within = False, var = ['coll_hours'])
anova_df.to_csv(output_path+"stats_files\\median_anova_cohort_wake_only.csv", float_format='%.4f')
stats_df.to_csv(output_path+"stats_files\\median_stats_cohort_wake_only.csv", float_format='%.2f')
posthoc_df.to_csv(output_path+ "stats_files\\median_posthoc_cohort_wake_only.csv",float_format='%.4f')

#slected only wake period from the mean and median dataframes
mean2 = mean[mean['period'] == 'Wake']
#remove SBH_0003 - missing sleep data
mean2 = mean2[mean2['subject'] != 'SBH0003'].reset_index(drop=True)
anova_df, stats_df, posthoc_df = _1wayanova(mean2, factor = 'COHORT', within = False, var = ['coll_hours'])
anova_df.to_csv(output_path+"mean_anova_cohort_wake_only.csv", float_format='%.4f')
stats_df.to_csv(output_path+"mean_stats_cohort_wake_only.csv", float_format='%.2f')
posthoc_df.to_csv(output_path+"mean_posthoc_cohort_wake_only.csv",float_format='%.4f')

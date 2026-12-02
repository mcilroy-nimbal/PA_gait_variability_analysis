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
from Functions import (wake_sleep, steps_by_day, step_density_sec, clustering,
                       read_demo_ondri_data, read_demo_data, stride_time_interval,
                       create_bin_files, create_density_files, select_subjects,
                       all_bouts_histogram, create_table, alpha_gini_bouts, get_demo_by_group)
from Gait_bout_basic_anal_graphs import (calc_basic_stride_bouts_stats, bouts_SML)
import numpy as np
import seaborn as sns
import datetime
import openpyxl
import warnings
warnings.filterwarnings("ignore")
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

#Gait bout bins Unboyted, up to 5, 5-10, 10-30, 30-60, 60-180, 160-600, >600)
bin_width_time = [5, 10, 30, 60, 180, 600]

#min and max # days to include
min_days = 7
max_days = 7

#------------------------------------------------------------------------------------
#                SELECT SUBJECTS
#------------------------------------------------------------------------------------
master_subj_list = select_subjects(nimbal_drive, study)
print('\nTotal # subjects: \t' + str(len(master_subj_list)) + '\n')
print('First 5 subject in list...' + str(master_subj_list[:5])+'\n')

#Read in the Demographic file and check total number
path = nimbal_drive + demo_path
demodata = read_demo_ondri_data(path)
subject_cohort = demodata[['SUBJECT','COHORT','AGE']]
counts = subject_cohort.groupby("COHORT").size().reset_index(name="n")
print('\nTotal # subjects in starting list: \t' + str(len(subject_cohort)) + '\n')

#seelct on thos in cohorts of interest, and over 49 years
group_name = ['Community Dwelling', 'PD', 'AD/MCI', 'CVD']
over40 = subject_cohort[subject_cohort["AGE"] > 49]
selected = over40[subject_cohort["COHORT"].isin(group_name)]
#special rule - subject OND09_SBH0202 is in wheel chair - so remove for this analysis
#TODO: check removal a specific subejct by id number
selected = selected[selected['SUBJECT'] != 'OND09_SBH0202']

print('\nTotal # subjects in all target groups list: \t' + str(len(selected)) + '\n')
counts = selected.groupby("COHORT").size().reset_index(name="n")
print(counts)

#rename column head to match steps files
selected = selected.rename(columns={"SUBJECT": "subj"})

#----------------------------------------------------------------------------------
#  Loop trhoguh each subject reading in STEPS, GAIT, NONWEAR, SLEEP files
#----------------------------------------------------------------------------------



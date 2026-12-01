# Cognitive-Science-Data-Analysis

This code repository processes HRV data from FirstBeat bodyguard devices and runs a Linear Mixed Model analysis.

# Structure

hrv_analysis_all_participants : One Python notebook which loads, preprocesses, and analyzes a given set of HRV data (provided in /data) from participants in our experiment.

/data : Meant to contain HRV data (not included in public repo). 

/data/block_times.csv : Outlines the timing for each participant for alignment with HRV data.

/data/hrv_output : Stores output from notebook (HRV outputs not included in public repo)

# How to run

The code can be run within the notebook, after selecting a python kernel. Ensure correct data exists in the /data folder beforehand.
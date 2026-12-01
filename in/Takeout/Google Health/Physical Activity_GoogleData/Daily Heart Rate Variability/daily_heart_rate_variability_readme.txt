Time Series Data Export

The Time Series export provides a detailed timeline of your tracked activity.

Files Included:
----------

daily_heart_rate_variability.csv      - Contains all data for this type.

Daily heart rate variability (HRV, the variation in time between heartbeats), measured during sleep.
Each entry has the following values:

    timestamp                                                          - Date and time at which the entry was logged.
    average heart rate variability milliseconds                        - The average of a user's heart rate variability during sleep. Heart rate variability is calculated as the root mean square of successive differences (RMSSD) of heartbeat intervals.
    non rem heart rate beats per minute                                - Non-Rapid Eye Movement (REM) heart rate.
    entropy                                                            - The Shannon entropy of heartbeat intervals.
    deep sleep root mean square of successive differences milliseconds - The root mean square of successive differences (RMSSD) of heartbeat intervals during deep sleep.
    data source                                                        - The origin or source of this data.

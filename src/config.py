SEED = 42
N_MACHINES = 100
N_DAYS = 100          # labelled days per machine -> 10,000 rows
HORIZON = 7           # predict failure within the next 7 days
SENSORS = ["temperature", "vibration", "pressure", "rpm"]
MISSED_FAILURE_COST = 10   # cost of a missed at-risk day
FALSE_ALARM_COST = 1

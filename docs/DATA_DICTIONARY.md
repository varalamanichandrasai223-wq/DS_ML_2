# Data Dictionary

|Field|Definition and provenance|
|---|---|
|demand, truck, seed|Requested vehicles per entry per hour, heavy-vehicle probability, generator seed|
|u, v, n|East and north velocity in m/s, junctions per side|
|cars|One array per SUMO vehicle with x m, y m, CO₂ mg/s and speed m/s|
|nodes|Junction ID, position, N/S and E/W halted counts, active direction or amber|
|grid|Rows increasing north and columns increasing east, excess mg/m³|
|time, rate, kg|Elapsed simulated seconds, instantaneous mg/s and cumulative kg|
|wait, travel|Mean over seconds of active vehicles’ current waiting duration, and mean trip seconds among completed trips only|
|queue, maxQueue|Time mean of total halted count and largest single direction count|
|completed, perHour|Arrivals and arrivals scaled to one hour|
|mean, peak|Space-time mean and maximum excess mg/m³|
|hotSeconds, area|Seconds with any cell above 50 mg/m³ and time-mean exceedance area in m²|
|action, terms, reward|Requested phase mask, most recent breakdown and episode sum|
|decisionMs, simSpeed|Mean decision milliseconds and simulated seconds per wall second. Live speed includes display pacing.|
|SD|Sample standard deviation across scenario seeds|

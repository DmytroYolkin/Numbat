# Test fixtures

`tegrastats_*.log` are **synthetic** lines in the documented tegrastats formats (JetPack 6 Orin Nano and
JetPack 5), written for parser tests. They are not measurements. Add a real log from the robot (EC-06, #19)
as `tegrastats_robot_<date>.log` and a test for it once one exists.

Expected values used in `test_tegrastats.py`:
- `tegrastats_jp6_orin_nano.log`: 6 samples; VDD_IN mean (4400+6200+9800+10000+9600+4600)/6 = 7433.3 mW; RAM used max 3420 MB of 7620 MB; GPU max 92 %; tj max 52.8 °C.
- `tegrastats_jp5.log`: 2 samples (one non-tegrastats line skipped); GPU sensor at −256 °C is ignored; 6 cores on.

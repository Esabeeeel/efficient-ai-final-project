#!/usr/bin/env bash
# Print the board state worth keeping next to timing results (model, CPU features, clock, temperature, throttling).
#   pi/scripts/board_info.sh > board-before.txt
uname -srvmo
if [ -f /proc/device-tree/model ]; then tr -d '\000' </proc/device-tree/model; echo; fi
grep -m1 PRETTY_NAME /etc/os-release
lscpu | grep -E 'Model name|^CPU\(s\)|Flags' || true
grep -m1 -E '^Features' /proc/cpuinfo || true
grep -E 'MemTotal|MemAvailable' /proc/meminfo
for f in /sys/devices/system/cpu/cpufreq/policy0/{cpuinfo_max_freq,scaling_cur_freq,scaling_governor} \
         /sys/class/thermal/thermal_zone0/temp; do
    if [ -r "$f" ]; then printf '%s ' "$f"; cat "$f"; fi
done
if command -v vcgencmd >/dev/null; then vcgencmd get_throttled || true; vcgencmd measure_temp || true; fi

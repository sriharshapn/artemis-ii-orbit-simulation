# Artemis II Orbit Simulation

Physics-based Artemis II trajectory simulation using Newtonian gravitation and RK4 integration.

## Features
- Earth gravity (mandatory) and optional Moon gravity
- Spacecraft position/velocity propagation over time
- Apoapsis, periapsis, and approximate period estimation
- Annotated trajectory visualization with legend and zoom inset

## Run

```powershell
& "C:/Users/sriha/AppData/Local/Python/pythoncore-3.14-64/python.exe" "artemis_sim.py"
```

## Output
- `artemis_orbit.png` (trajectory plot)

## Assumptions
- Point-mass Newtonian gravity
- Earth at origin
- Moon circular orbit around Earth
- Single impulsive injection burn at simulation start
- No drag and no post-injection thrust

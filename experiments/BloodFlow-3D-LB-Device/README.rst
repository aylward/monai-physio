Rigid aorta: a sphere in a live lattice-Boltzmann flow
======================================================

Can ``WarpFlowLB`` update the Tutorial 22 aorta flow while a user inserts, drags
and removes a device? This experiment puts a rigid 10 mm sphere in the 20 mm
mid-descending aorta, without changing the solver, and measures the speed, the
stability and the agreement with full runs that contain the sphere. It is for
research and education, not for planning a device.

How it works
------------

* **The device** (``device.py``) is a closed triangle mesh. At each update the
  lattice nodes in it become solid, nodes that it uncovers are refilled from
  their fluid neighbors, and links that cross it become wall links. The vessel's
  own links and the solver's lattice step do not change. The surface moves by at
  most half a lattice spacing per 1 ms of flow, and grows or shrinks when the
  device is inserted or removed. Its wall velocity is zero, also while it moves.
  An update visits only the lattice layers near the device.
* **Limits.** Keep the device clear of the ports, whose flow counts the nodes that
  it covers, and narrower than the lumen. The prototype checks neither.
* **Launches without readback.** ``launch`` queues 1 ms of flow and ``sync``
  waits for the queue and reads the results once. Together they give the same
  flow as ``WarpFlowLB.step``, bit for bit over the 100 ms tested.
* **The baseline** has the sphere's reversed triangles as part of the vessel
  surface, and the same outlets as the run without a sphere.
* **A finer run** (``AortaProcessFlowLiveLB.refined``) continues the live flow on
  another lattice, with the sphere as part of the vessel wall. Pressure and velocity
  are interpolated and the outlet pressures copied (``WarpFlowLB.start_from``).
* **A finer box** (``refinement.py``, a prototype outside the package) halves the
  spacing in a part of the lattice, and may hold another box. The coarse populations
  beside it fill two layers of fine ghost cells, linearly in space and shifted to the
  time at which they enter. The mean of eight fine cells goes back. The mass that is
  lost where the vessel wall crosses a side of the box is measured and returned there in
  every step.
* **A second solver** (``compare_solvers.py``) computes the same vessel, sphere,
  inflow and outlets with ``WarpFlowNS``, finite elements for the Navier-Stokes
  equations, and its second-order time scheme (``time_order=2``). It shares no solver
  code with the lattice, but the vessel, the inflow and the model of the outlets. Its
  outlets get 4% more compliance, which is what the slightly compressible blood of the
  lattice stores.
* **The force** is the momentum exchanged on the device's links, averaged over
  the last two lattice steps. Near a relaxation time of 1/2 a part of the
  populations changes sign every step, which makes the force of one step alone
  unusable.

How to run
----------

From this directory, with this package installed, a CUDA GPU and the output of
Tutorial 22 (``aorta_flow.usd``, through ``MONAI_PHYSIO_OUTPUT_DATA_DIR`` or
``tutorials/output``)::

  python run.py links              # device links against the merged surface
  python run.py speed 1.0          # alone on the GPU, several times; also 0.75
  python run.py aorta 1.0          # insert, hold, drag 30 mm twice and remove
  python transplant.py             # one developed flow, stepped both ways
  python compare_aorta.py none 0   # also there 0, baseline 0-2 and live 0-2
  python compare_aorta.py          # live insertion against full runs
  python creeping.py               # force against the creeping-flow solution
  python run.py tube 1.0           # also 0.75, 0.5, 0.375, 0.25 and 0.1875
  python run.py tube 1.0 --empty   # also 0.75, 0.5 and 0.375
  python run.py tube 1.0 --halfway
  python run.py tube 0.25 --smagorinsky 0   # no eddy viscosity; also 0.1875
  python run.py tube 0.25 --smagorinsky 0 --empty
  python run.py tube 0.25 --smagorinsky 0 --magic 0.1875   # 3/16; also 0.1875
  python compare_tubes.py 0.1875_s0 1 0.75 0.5 0.375 0.25 0.1875 0.25_s0 \
      --empty 0.25_s0_empty
  python compare_tubes.py 0.5 1_halfway 1   # the reference comes first
  python transfer.py               # a finer run that starts from the live flow
  python compare_spacing.py 1.0    # the aorta; also 0.75, 0.5, 0.375 and 0.25
  python compare_spacing.py 1.0 --empty     # also 0.75, 0.5, 0.375 and 0.25
  python compare_spacing.py 0.25 --smagorinsky 0   # also with --empty
  python compare_spacing.py 0.5 --empty --sound 40 # double the sound speed
  python compare_spacing.py 0.5 --beats 12 --start rest   # also live and high
  python compare_spacing.py        # compares the spacings and the starts
  python check_ns.py vortex 2 1.0  # Navier-Stokes alone: time scheme, step in ms
  python check_ns.py sphere 0.1 0.2         # element sizes on sphere and tube
  python compare_solvers.py mesh medium     # also coarse and fine, and --empty
  python compare_solvers.py systole ns medium      # also coarse and fine
  python compare_solvers.py systole ns medium --empty
  python compare_solvers.py systole lb 0.5         # also 1, 0.375, 0.25; --empty
  python compare_solvers.py systole lb 0.25 --smagorinsky 0   # also --empty
  python compare_solvers.py systole lb 0.5 --sound 40
  python compare_solvers.py systole lb 0.25 --smagorinsky 0 --sound 40
  python compare_solvers.py systole lb 0.5 --magic 0.1875     # also 0.25
  python compare_solvers.py beats medium    # also coarse, and --empty
  python compare_solvers.py mesh coarse --empty --vessel 1.4
  python compare_solvers.py beats coarse --empty --vessel 1.4
  python compare_solvers.py        # compares the two solvers
  python carried_eddy.py           # an eddy that passes a finer box
  python sphere_benchmark.py 100   # the published case; also 300
  python compare_refinement.py tube 0.5 1 --fine-smagorinsky 0   # a 0.25 mm box
  python compare_refinement.py tube 0.5 2 --fine-smagorinsky 0 --beats 4
  python compare_tubes.py 0.25_s0 refined_0.5_1_f0 --empty 0.25_s0_empty
  python compare_tubes.py refined_0.5_1_f0 refined_0.5_2_f0 --empty 0.25_s0_empty
  python compare_refinement.py aorta 0.5 1 --fine-smagorinsky 0  # also --empty
  python compare_refinement.py aorta 1 1   # the box for a live view; also --empty
  python refined_speed.py          # alone on the GPU
  python compare_spacing.py        # compares the boxes too
  python placements.py run mid quick      # one ejection; the others are in the file
  python placements.py run mid quick --empty   # the vessel without the sphere
  python placements.py run between quick --centered   # its own boxes; also --empty
  python placements.py reach 10    # stations where the boxes fit; also 6 and 14
  python placements.py compare

Each writes its records to ``output/``, which is not in the repository.

What it shows
-------------

The numbers are from one GPU (RTX PRO 6000 Blackwell Max-Q, Windows, Warp 1.20).

**Speed.** Flow computed in a 33 ms frame, from median times, in batches of 8
launches with no other work on the GPU. The target was 8 ms with a moving device.

=========  ========  ====  ==============  ==============
Spacing    Nodes     Runs  Device still    Device moving
=========  ========  ====  ==============  ==============
1 mm       135,881   5     14.9 - 15.5 ms  10.2 - 10.8 ms
0.75 mm    321,851   2     6.9 ms          5.5 ms
=========  ========  ====  ==============  ==============

* 1 mm meets the target and 0.75 mm does not. The view is slow motion: a third of
  real time during a drag and almost half with the device at rest.
* Tracers and drawing are not included and will take a part of this.
* A readback after every launch lowers 1 mm to 7.2 - 8.5 ms with a moving device.
* Other programs on the GPU slow this down: in earlier runs, whose records were not
  kept, 1 mm then missed the target.

**Stability** (1 mm). The sphere was inserted 60 ms before peak inflow, dragged
30 mm and later back, each time from 30 ms before the peak, and removed at a peak.
The root pressure stayed within 1.4 mmHg of an undisturbed run (limit 5 mmHg), the
largest Mach number was 0.057 (0.046 without the sphere), the mass residual with
the sphere at rest was below 2e-4, and removal restored every link. The largest
force on the sphere, sampled every ms, was 22 mN, just after the insertion, and
20 mN while dragged. These values hold for this schedule. The mass balance is not
checked while the sphere moves, because it then adds and removes nodes.

**Same treatment of the sphere.** Inserted and merged spheres give the same fluid
nodes and cut links, with wall distances within 4e-5 of a spacing. Stepping one
developed flow in both solvers, the velocities differ by less than 2e-6 for
400 ms, and by 0.2% after two beats; the live solver differs from itself by 0.4%
after its populations are changed by 1e-5.

**Live insertion against full runs** (1 mm). Mean velocity of 12 beats by phase,
from one diameter upstream of the sphere to five downstream, three runs of each
kind from differently disturbed flows. Differences are relative to the change that
the sphere makes, so ignoring the sphere scores 1.

=============================================  ============
Runs compared                                  Difference
=============================================  ============
Baseline and baseline                          0.20 - 0.27
Live and live                                  0.15 - 0.41
Live and baseline                              0.16 - 0.41
Live and baseline with the sphere 30 mm away   1.20 - 1.23
Mean of the live runs, mean of the baselines   0.11
=============================================  ============

The wake varies from beat to beat and from run to run at this spacing. The live
runs show no bias beyond that: of the ten ways to split the six runs in two halves,
seven part the means further than live and baseline. Three runs of each kind would
not show a small bias. A single live run cannot be expected to match a single
baseline better than about 0.4, so a limit should apply to means of several runs.

The first comparison of Tutorial 26, three runs of six beats of each kind, missed its
limit at 175 mm (0.251 against 1.5 times the scatter, 0.226) and met it at 205 mm.
Eight runs of 12 beats of each kind at 175 mm then differed by 0.07, where their
scatter alone gives 0.08 (p = 0.55 by permutation), so scatter explains the miss; a
bias below about 0.1 is not excluded. Three equal runs of each kind miss such a limit
in about 4% of the comparisons. The tutorial therefore averages 24 beats, with the
same limits. With the same seeds, so probably with the same first six beats, it then
met them: 0.113 at 175 mm and 0.124 at 205 mm (limit 0.15), where the scatter alone
gives 0.080 and 0.085. Equal runs part this far in only about 5% of the comparisons,
so a small real difference is possible: up to about 0.1 at 175 mm, where the eight
runs limit it, and about 0.15 at 205 mm, where they were not repeated.

**Force.** For steady creeping flow past a fixed sphere of half the tube's
diameter the wall factor is 5.19, 5.03 and 5.00 with 10, 16 and 20 nodes per
diameter, against 4.97 by the formula of Haberman and Sayre (1958). A separate
solution of the Stokes equations, not included here, gave 5.00. This checks the
force on the links and its units at a Reynolds number of 0.05 and a relaxation time
near 1. It does not check the drag at the aorta's settings (about 1,100 at peak, and
0.5003).

**A finer run from the live flow** (``transfer.py``), from 1 to 0.5 mm with the sphere
in place, against the 1 mm flow that goes on. On the same spacing the new flow equals
the old one exactly before its first step.

==============================  =============  =============  ============
Quantity                        Late filling   Peak inflow    Limit
==============================  =============  =============  ============
Root pressure, largest          0.03 mmHg in   0.39 mmHg in   0.1 and
difference                      30 ms          10 ms          0.5 mmHg
Mass residual                   3e-5           5e-6           1e-3
Flow through six sections away  below 0.1% of  0.4 - 1.3%     1%
from the sphere, at the start   peak inflow
==============================  =============  =============  ============

* **One of the six sections misses its limit** at peak inflow: 1.28%, 310 mm from the
  root. The others change by 0.4 - 0.8%. After 10 ms the sections differ by 0.1 - 1.04%.
* The limits test only the start. In a longer check, which ``transfer.py`` does not
  repeat, the two flows then parted by about 2% in the descending aorta and by 1 mmHg at
  the root within 40 ms, because the lattices differ.
* The start disturbs the flow, because the viscous stress is not carried over. Continued
  on the same lattice from peak inflow, the root pressure was up to 0.8 mmHg off within
  the first 20 ms. The force on the sphere, read every ms, was up to 39% off, and up to
  19% after 40 ms. Do not read the force before that has died out. ``transfer.py`` does
  not repeat this measurement.

**Where the run starts** (0.5 mm, 3 beats discarded and 12 averaged). A run that starts
from the live flow is compared with one from rest, whose outlets start at the pressures
of the saved flow.

=============================  ===========  ===============  ============
Quantity                       From live    Outlets 3 mmHg   Limit
                               flow         too high
=============================  ===========  ===============  ============
Mean root pressure             0.002 mmHg   0.21 mmHg        0.1 mmHg
Force curve                    0.4%         0.1%             5%
Velocity around the sphere     0.18         0.03             0.2
=============================  ===========  ===============  ============

* The run from the live flow is within all limits, and the second column shows that the
  pressure limit can fail. The run from rest starts with settled outlet pressures and
  agrees after three beats, so starting from the live flow saves at most those three. It
  serves to continue the moment that is shown.
* The velocity is close to its limit. The scatter within the two runs alone would give
  about 0.13, and 2 of the 35 ways to split their periods in two halves part them at
  least as far, so one run of each kind cannot tell an effect of the start from chance.
  The two runs from rest follow the same path (0.03) and are not independent. The
  scatter within one run may therefore understate the error of its velocity. In systole
  the live start and the start from rest differ by 0.08.

**Resolution, tube.** Flow of the descending aorta (70% of the inflow) in a straight 20
mm tube, sphere 1.5 mm off the axis, mean of four beats by phase after two. The
differences are from the last row. That of the velocity is relative to the change that
the sphere makes, so ignoring the sphere scores 1. Systole is the phases whose
root-mean-square speed without the sphere is above half its largest value. Both parts of
the ratio are summed over all points and phases before they are divided, so phases with
little flow cannot dominate it. The change that the sphere makes is 50 mm/s (root mean
square) over the beat and 76 mm/s in systole, where the flow has 134 and 252 mm/s, so
0.10 is 5 mm/s over the beat. The empty tubes are compared with 0.25 mm without eddy
viscosity, relative to the whole flow. The sphere changes 37% of it, so 22% is 0.58 on
the scale of the velocity columns.

===================  ==========  ==========  ==========  ==========  ==========
Spacing              Velocity,   Velocity,   Peak drag   Drag curve  Empty tube
                     beat        systole
===================  ==========  ==========  ==========  ==========  ==========
1 mm                 0.98        0.85        10.4 mN     83%         22%
0.75 mm              0.91        0.64        8.1 mN      40%         10%
0.5 mm               0.66        0.36        7.1 mN      21%         4%
0.375 mm             0.46        0.23        6.7 mN      12%         3%
0.25 mm              0.22        0.09        6.3 mN      5%          -
0.1875 mm            0.10        0.03        6.2 mN      3%          -
Without eddy viscosity:
-------------------------------------------------------------------------------
0.25 mm              0.18        0.09        6.1 mN      2%          -
0.1875 mm            -           -           6.0 mN      -           -
===================  ==========  ==========  ==========  ==========  ==========

* An earlier version of this table took 0.375 mm as its reference. That lattice is
  itself 12% off in the drag curve, so the table understated the errors: it gave 8% for
  0.5 mm.
* With an assumed order of 1 to 2 the peak drag extrapolates to 5.9 - 6.0 mN, and to
  6.1 mN with the other wall parameter below. The finest run is thus within about 3% of
  the limit, and 1 mm is 70 - 76% above it. The sound speed is about 20 m/s at every
  spacing, so its error (0.7% of the drag at 0.25 mm in an earlier test) stays in these
  limits.
* The standard error of the velocity is 0.21 at 1 mm, where the peak drag of single
  beats is 9.9 - 11.1 mN, and at most 0.04 elsewhere.
* **Eddy viscosity** (Smagorinsky constant 0.1) raises the peak drag by 4% at 0.25 mm
  and 2% at 0.1875 mm. Without it the tube stayed stable there for six beats. At 0.375
  mm and coarser it diverged in earlier tests.
* **The wall collision parameter** (``MAGIC``, 0.01) matters for the wake. With 3/16
  instead, and no eddy viscosity, the peak drag changes by about 1% and the drag curve
  by 4 - 5%, but the velocity by 0.57 at 0.25 mm and 0.40 at 0.1875 mm (0.29 and 0.18 in
  systole). At 0.25 mm the run with 0.01 is nearer to both finest runs (0.18 and 0.41,
  against 0.59 and 0.49 with 3/16), so 0.01 is the better choice there. At 0.1875 mm
  nothing here shows which is right, and the wake is uncertain by about their
  difference. The eddies that are left after systole are the most sensitive part.
* Halfway bounce-back on the sphere is no remedy: at 1 mm the difference from
  0.5 mm was 0.99, against 0.86 with interpolated links, and the peak drag 16 mN.

**Resolution, aorta.** The sphere 175 mm from the root as part of the wall, 3 beats
discarded and 6 averaged, one run of each kind. Columns as for the tube, and velocities
with their standard error from the two periods of three beats. The differences are from
the last row, so the row for 0.25 mm above it shows the effect of the eddy viscosity on
the same lattice, not the error of 0.25 mm. The pressure loss is the mean pressure on a
disc 15 mm upstream of the sphere less that on a disc 30 mm downstream, less the same
difference without the sphere; its peak is the largest value in the mean beat. The force
is its part along the vessel. The change that the sphere makes to the velocity is 55
mm/s over the beat and 78 mm/s in systole, where the flow has 148 and 280 mm/s.

===================  ===========  ===========  ==========  ======  =========  =======
Spacing              Velocity,    Velocity,    Peak force  Force   Peak loss  No
                     beat         systole                  curve              sphere
===================  ===========  ===========  ==========  ======  =========  =======
1 mm                 0.91 ± 0.13  0.84 ± 0.12  13.8 mN     98%     87 Pa      19%
0.75 mm              0.76 ± 0.17  0.67 ± 0.11  10.6 mN     52%     54 Pa      14%
0.5 mm               0.60 ± 0.16  0.39 ± 0.07  8.0 mN      16%     32 Pa      9%
0.375 mm             0.43 ± 0.14  0.26 ± 0.05  7.4 mN      9%      30 Pa      7%
0.25 mm              0.24 ± 0.15  0.12 ± 0.06  7.0 mN      4%      28 Pa      3%
Without eddy viscosity:
-------------------------------------------------------------------------------------
0.25 mm              0 ± 0.15     0 ± 0.06     6.8 mN      -       26 Pa      -
===================  ===========  ===========  ==========  ======  =========  =======

* **At 1 mm the wake is not resolved**, the peak force is twice and the peak pressure
  loss more than three times that of the finest run. None of them is to be read as the
  real flow. Agreement of live runs with baselines on the same lattice does not show
  otherwise.
* **Where 1 mm is wrong.** The change that the sphere makes, taken on each lattice by
  itself, differs by 0.96, so the error of the vessel's own flow does not explain the
  result. From 5 mm upstream of the sphere's center to 5 mm downstream it differs by
  0.59, over the next 10 mm by 0.71, and from 15 mm on by 1.1 - 1.3: more than one
  diameter behind the sphere the 1 mm flow is further from the finest run than if the
  sphere changed nothing. At 0.5 mm the values are 0.30, 0.48 and 0.8.
* At 0.5 mm the peak force is 17% and the peak loss 23% above the finest run.
* The finest run is not exact either. The peak force of the three runs from 0.5 to 0.25
  mm extrapolates to 6.6 mN with the fitted order of 1.6, and orders 1 to 2 from the
  last two spacings give 6.2 - 6.7 mN. In the tube the step from 0.25 to 0.1875 mm
  changed the velocity by 0.18, and the wall collision parameter alone changed it at
  0.25 mm by 0.57, and by 0.29 in systole. The velocity columns are thus distances from
  one run, not errors.
* **Scatter.** Two equal runs at 0.25 mm would differ by about 0.21, and 0.09 in
  systole, so the 0.24 at 0.25 mm is not resolved. The peak force of the two periods
  differs by 3% at 1 and 0.75 mm and by less than 1% from 0.5 mm, the peak loss by at
  most 4% and 1%.
* The mean root pressure, 92.1 - 92.3 mmHg, hardly depends on the spacing (by phase, 1
  mm and the finest run differ by up to 1.2 mmHg), and the sphere changes it by less
  than 0.1 mmHg. It says nothing about the error around a device.
* A beat with the sphere takes 31 s at 0.5 mm, 92 s at 0.375 mm and 430 s at 0.25 mm.
* An earlier version gave a peak force of 7.6 mN at 0.5 mm. It read the force only every
  40 ms, and missed the peak.

**The second solver alone** (``check_ns.py``). A vortex of 2.5 mm radius and 0.2 m/s,
carried at 0.4 m/s for 80 ms on 0.5 mm elements, is an exact solution. The effective
viscosity is that of the fluid in which the vortex would have faded as much, over the
true one: the first number is from the energy, the second from the best fit.

===========================  =============  =============  =====
Quantity                     First order    Second order   Limit
===========================  =============  =============  =====
Viscosity, steps of 1 ms     2.29 and 2.90  1.12 and 1.14  1.15
Viscosity, steps of 0.5 ms   1.66 and 1.76  1.02 and 1.02  1.05
Velocity error, 1 ms         0.44           0.074          -
Velocity error, 0.5 ms       0.24           0.018          -
===========================  =============  =============  =====

* The error of the second-order scheme falls 4.2 times when the step is halved (at least
  3 required). The first-order scheme fails both limits. Elements of irregular shape
  change the second-order values by less than 0.01.
* The scheme needs small steps. At 2 ms the effective viscosity is 1.6 - 1.9.
* The force in slow flow past the sphere of half the tube's diameter gives a wall factor
  of 4.990, 4.994 and 4.995 with elements of 0.1, 0.07 and 0.05 mm on a sphere of 2 mm,
  against 4.97 by the formula (limit 3%).

**First systole, two solvers.** From rest at 0.2 s of the first beat, sphere 175 mm from
the root as part of the wall. Velocities in acceleration (0.46 s), at peak flow (0.52 s)
and in deceleration (0.62 s) are compared with those of the finest Navier-Stokes (NS)
mesh, relative to the change that the sphere makes on the finest lattice at that time.
The force is its peak, and the time that of the run alone on the GPU. The element sizes
are medians on the sphere and in the wake; the rest of the vessel has 2.3 mm.

==========================  ========  ============  =========  ============  ======
Run                         Force     Acceleration  Peak flow  Deceleration  Time
==========================  ========  ============  =========  ============  ======
Navier-Stokes:
-----------------------------------------------------------------------------------
0.67 / 1.02 mm, 1 ms        6.46 mN   0.05          0.07       0.45          2 min
0.41 / 0.83 mm, 0.71 ms     6.53 mN   0.02          0.03       0.33          6 min
0.33 / 0.50 mm, 0.5 ms      6.55 mN   -             -          -             35 min
Lattice:
-----------------------------------------------------------------------------------
1 mm                        10.63 mN  0.63          0.69       0.99          1 s
0.5 mm                      7.68 mN   0.32          0.30       0.66          14 s
0.375 mm                    7.23 mN   0.28          0.20       0.56          40 s
0.25 mm                     6.84 mN   0.27          0.12       0.46          3 min
0.25 mm, no eddy viscosity  6.59 mN   0.27          0.12       0.45          3 min
The same, --sound 40        6.62 mN   0.09          0.11       0.44          6 min
==========================  ========  ============  =========  ============  ======

=========================================  ===========  =====
Gate, at peak flow                         Found        Limit
=========================================  ===========  =====
Two finest NS meshes, velocity             0.03         0.10
Two finest NS meshes, peak force           0.3%         3%
Finest NS and finest lattice, velocity     0.12         0.15
Finest NS and finest lattice, peak force   0.5%         5%
The same with the sphere left out          0.99 - 1.03  > 0.8
=========================================  ===========  =====

* **At peak flow the solvers approach each other.** The finer the lattice, the nearer it
  is to the finite elements: the difference falls with the spacing to the power of about
  1.3. The eddy viscosity changes the velocity at 0.25 mm by 0.03 and the peak force by
  4%.
* **The 0.5% in the peak force is partly chance.** The lattice force still falls with
  the spacing, towards 6.1 - 6.5 mN with orders 1 to 2, while that of NS rises. With
  eddy viscosity the finest lattice is 4% above NS.
* **The lattice delays the flow a little.** Its blood is slightly compressible and is
  stored along the vessel while the pressure rises, so that up to 7% less of it reaches
  the sphere in acceleration than with NS, and 2% less at the peak force. Most of the
  0.27 at 0.46 s is this, on every lattice below 0.5 mm: the limit of 0.15 is met near
  peak flow, not all through the systole. With double the sound speed (``--sound 40``)
  three quarters of what was missing arrives, and the solvers are within 0.09 at 0.46 s.
* What is left at peak flow, 0.11, comes from neither. Half of it (of its square) lies
  between 5 and 15 mm behind the center of the sphere, in the layer of shear that the
  sphere sheds.
* **In deceleration they do not agree**, and neither solver agrees with itself: the two
  finest NS meshes differ by 0.33, and the lattices of 0.375 and 0.25 mm by the same. A
  finer lattice lowers the difference between the solvers, but a finer NS mesh raises
  it, from 0.29 to 0.46 for 0.25 mm. The wake then breaks up, and small differences
  grow. Nothing here shows its true form.
* **NS supports the wall collision parameter of the solver** (``MAGIC``, 0.01). With
  3/16 the lattice is further from NS at peak flow: 0.50 instead of 0.30 at 0.5 mm, and
  0.17 instead of 0.12 at 0.25 mm. With 3/16 and no eddy viscosity the flow in the aorta
  diverges at 0.25 mm.
* The time scheme matters here too: the first-order one gives 6.82 mN on the coarsest
  mesh, and velocities that are 0.15 from the finest mesh at peak flow instead of 0.07.
  Halving the step or refining the rest of the vessel (1.9 mm) changes the coarsest run
  by at most 0.05 at peak flow, and its peak force by less than 1%.

**Averaged beats, two solvers.** The two coarser NS meshes start from the velocity and
the outlet pressures of the 0.5 mm lattice, discard 3 beats and average 6, with and
without the sphere, as the lattices do. Velocities are relative to the change that the
sphere makes in the run compared with: the finest lattice (0.25 mm without eddy
viscosity), or the finer of the two NS meshes. The standard error of a velocity is 0.12
- 0.17 over the beat, and 0.05 - 0.07 in systole (0.11 - 0.12 at 1 and 0.75 mm).

==========================  ======  =======  ======  =======  ========  =========
Run                         From lattice     From NS          Peak      Peak loss
--------------------------  ---------------  ---------------  --------  ---------
..                          Beat    Systole  Beat    Systole  force
==========================  ======  =======  ======  =======  ========  =========
1 mm                        0.91    0.84     0.93    0.85     13.8 mN   87 Pa
0.75 mm                     0.76    0.67     0.82    0.69     10.6 mN   54 Pa
0.5 mm                      0.60    0.39     0.72    0.47     8.0 mN    32 Pa
0.375 mm                    0.43    0.26     0.60    0.37     7.4 mN    30 Pa
0.25 mm                     0.24    0.12     0.53    0.33     7.0 mN    28 Pa
0.25 mm, no eddy viscosity  -       -        0.50    0.31     6.8 mN    26 Pa
NS, 0.67 / 1.02 mm          0.51    0.34     0.35    0.21     6.6 mN    25 Pa
NS, 0.41 / 0.83 mm          0.50    0.31     -       -        6.6 mN    25 Pa
==========================  ======  =======  ======  =======  ========  =========

========================================  =====  =====
Gate, finer NS mesh and finest lattice    Found  Limit
========================================  =====  =====
Velocity, whole beat                      0.50   0.29
Velocity, systole                         0.31   0.15
The same with the sphere left out, beat   1.00   > 0.8
========================================  =====  =====

The limit is 0.15 or 1.5 times the standard error of the two runs together, whichever is
larger.

* **The velocities miss the limit.** The solvers differ by more than either changes in
  its last step of refinement: 0.35 for NS, and 0.40 for the lattice from 0.375 to 0.25
  mm (0.21 and 0.24 in systole). They are nearest at peak flow (0.20 at 0.53 s), and
  0.55 - 0.75 apart from 0.7 s until the next systole.
* **The force and the pressure loss agree**: the peak force within 3%, the force curve
  within 5% and the peak loss within 4%. No limit was set for them.
* **The flow differs before it meets the sphere.** Without the sphere the solvers differ
  by 12% of the flow, which is 0.31 on the scale of the table. The first systole did not
  show this, because it starts from rest. The averaged beats carry the eddies that the
  arch leaves from one beat to the next.
* **The wakes differ too.** The change that the sphere makes, taken in each solver by
  itself, differs just as much (0.53). The vessel's own flow therefore does not explain
  the difference by itself.
* **The NS meshes are a likely part of the cause.** The two runs differ in the elements
  around the sphere and in its wake, and in the time step (1 and 0.71 ms). Their
  difference does not show the error of the 2.3 mm elements in the rest of the vessel,
  the arch included. With 1.9 mm there the coarser mesh without the sphere comes nearer
  to the finest lattice, from 0.31 to 0.26, and in both periods of three beats. This is
  one run, and most of the difference remains.
* **The compressible blood of the lattice is not the main cause.** With double the sound
  speed the 0.5 mm lattice without the sphere is as far from NS as before (0.38). It
  still delays the flow in acceleration, as in the first systole.
* Small changes move the flow without the sphere by 0.17 - 0.23: the second NS mesh with
  its shorter time step, the 1.9 mm elements, and double the sound speed. For the
  lattice this is within 1.5 times the standard error of the two runs together (0.13).
  For NS it is not (0.05 and 0.07), so the standard errors of NS may be too small.
* So neither solver is a reference for the wake over whole beats, and nothing here shows
  which is nearer to the truth. The finest NS mesh would not settle it, because it has
  the same elements in the arch.
* **The error of 1 mm does not depend on the choice.** From either solver the velocity
  is off by about 0.9, the peak force is twice as large and the peak loss 3.3 or 3.4
  times. The change that the sphere makes, taken in each run by itself, is off by more
  than itself from 15 mm behind the sphere on (1.1 - 1.3). At 0.5 mm the peak force is
  17 - 20% and the peak loss 23 - 28% too high.

**Finer boxes** (``refinement.py``). Inside a box the lattice has half the spacing and
half the step. The limits were set before the runs.

*The coupling alone* (``sphere_benchmark.py``). A sphere in a uniform stream, in a tube
of ten diameters whose wall moves with the stream, with 5 nodes per diameter far from
the sphere and 40 on it, in three nested boxes:

=====================================  ======  =============  =====
Quantity                               Found   Published      Limit
=====================================  ======  =============  =====
Drag coefficient, Reynolds number 100  1.101   1.06 - 1.10    -
Length of the wake in diameters, 100   0.87    0.86 - 0.88    -
Drag coefficient, 300                  0.664   0.656 - 0.665  3%
Vortices shed while the stream passes  0.135   0.134 - 0.137  5%
one diameter, 300
Mean side force coefficient, 300       0.066   0.065 - 0.070  -
=====================================  ======  =============  =====

* The published values are for an unbounded stream. A moving tube of ten diameters
  raises the drag at 100 by 0.9%, to 1.10.
* The range of the drag at 300 is that of the finest published computations. Others, and
  an experiment, give 0.62 - 0.68. For the drag at 100 one computation gives 1.13, and
  for the side force others give 0.061 and 0.071.
* The relaxation times are farther from 1/2 here than in blood, so this does not test
  the coupling at the aorta's settings.
* An eddy that is carried into a box in the middle of the tube (``carried_eddy.py``) has
  a velocity error of 0.092 when its center reaches the far side (80 ms), against 0.105
  without a box and 0.041 with the finer spacing everywhere. After it has left the box
  (105 ms) the values are 0.143, 0.150 and 0.094. Copying the coarse values into the box
  instead gives 0.131 and 0.184. A box over the whole width, as used below, gives 0.090
  and 0.137.

*Tube and aorta.* 0.5 mm with one box of 0.25 mm over the whole lumen, from 1.5
diameters upstream of the sphere's center to 6.5 downstream, compared with 0.25 mm
everywhere. The box has no eddy viscosity, nor has the reference. This is one position
in one aorta, with one run of each kind. The velocity is compared from 1.5 diameters
upstream of the center, where the box starts, to 5.5 downstream, at the points that lie
in the flow of all runs named in one comparison; another choice of runs changes it by up
to about 0.01. The force is its part along the vessel.

===============================  ==========  ========  ==========  ========
Quantity                         Tube        Limit     Aorta       Limit
===============================  ==========  ========  ==========  ========
Force curve                      0.9%        1%        0.9%        2%
Velocity, beat                   **0.17**    0.10      0.34        0.35
Velocity, systole                0.07        -         **0.21**    0.16
Velocity, beat, in mm/s          8.4         -         18          -
Velocity, systole, in mm/s       5.3         -         16          -
Peak force                       6.07 mN     -         6.78 mN     -
Its reference                    6.10 mN     -         6.78 mN     -
Peak loss                        -           -         26.3 Pa     -
Its reference                    -           -         26.4 Pa     -
Loss curve                       -           -         3.9%        -
Mass residual                    1.2e-4      1e-3      3.2e-4      1e-3
Mass error over all beats        0.0002%     0.05%     0.001%      0.05%
Pressure step at a side          1.0 Pa      5 Pa      0.6 Pa      5 Pa
Nodes                            1.9 mill.   -         2.6 mill.   -
Nodes of the reference           2.4 mill.   -         8.7 mill.   -
Time for a beat                  -           -         114 s       -
Time of the reference            -           -         430 s       -
===============================  ==========  ========  ==========  ========

* **The velocity misses its limit** in the tube, and in the aorta in systole. The limits
  of the aorta are 0.15 or 1.5 times the standard error of the two runs together, as for
  the two solvers above. Over the whole beat that is 0.35, so the 0.34 shows little: the
  scatter alone would give 0.24.
* **The force curve and the peak pressure loss agree** within 1%, in about a quarter of
  the time. The curve of the loss is 3.9% off, of which the scatter explains about 1.6%,
  and its mean is 1.8% too low. In the tube the force across the vessel, up to 1.5 mN,
  is 4.7% off, and the third lattice below changes it by 13%. In the aorta it was not
  recorded.
* 0.375 mm everywhere takes 92 s for a beat and is 9% off in the force curve and 12% in
  the peak loss and in the loss curve. It has eddy viscosity, without which it diverged
  in the tube; at 0.25 mm that alone makes 4% in the force curve and 5% in the peak
  loss. Its velocity, 0.43 and 0.26 in systole, is from the table of the spacings, on
  slightly fewer points. There the box has 0.35 and 0.21, and the limits are 0.37 and
  0.17.
* The error of the velocity in the tube is 4 - 11 mm/s at every phase. That is 1% of the
  flow past the sphere at its peak (340 mm/s), and about 40% of it at the end of the
  beat, when 21 mm/s are left (59% of the 16 mm/s that flow without the sphere).
* **The flow that enters the box** comes from the coarse lattice. Without the sphere the
  aorta differs from the reference by 8% of the flow; with 0.5 mm everywhere it is 9%.
* **The error arises upstream of the sphere**, in the coarse lattice there and where the
  flow passes from one lattice to the other. Tests in tubes, by scripts that are not
  included here, show it. With 1 mm and a box of 0.5 mm, compared with 0.5 mm
  everywhere, the error is 0.28 with a box as in the table, 0.19 with one that starts 5
  mm behind the inlet and 0.003 with one that starts at the inlet, which
  ``refinement.py`` itself does not allow. A coarse gap between the inlet and the sphere
  brings back 0.14 - 0.18, whether it is 2, 6 or 10 mm long. With 0.5 and 0.25 mm in a
  tube of half the size the error falls only from 0.08 to 0.03, and a gap of 1 or 3 mm
  brings back 0.06. The aorta was not tested. The small error that arrives at the sphere
  grows in the wake from peak flow on. A longer box helps little: 0.14 from 3 diameters
  upstream, and 0.12 with 5 mm of coarse lattice left at each end of the tube.
* **Beside the wall the coupling is of first order.** Where the vessel wall crosses the
  side of a box, the velocity in the next millimeter is off by about 5% of the mean
  speed, and the wall force by that of about 10 mm of tube at each side (steady flow in
  a tube of 10 mm). Do not read the wall shear within three coarse cells of such a side.
  Corrections lowered this error, but the flow past the sphere did not improve.
* The mass that is lost where the wall crosses a side, up to 0.2% of the peak inflow in
  the tube, goes back to the coarse nodes beside the box.
* In that one layer of coarse nodes the mean pressure is 5.3 Pa off in the tube and 6.6
  Pa in the aorta. The returned mass is not the main cause: in a short test the layer
  was nearly as far off without it. The pressure step in the table leaves this layer
  out, which was decided after the first run: its step, measured with the layer, was 7.5
  Pa and missed the limit. Measured in this way, the final version would miss it too.
* The upstream disc of the pressure loss crosses this side of the box. The error of the
  layer is nearly the same with and without the sphere (6.6 and 6.5 Pa), so it cancels
  in the loss. With a side 10 mm further upstream, tested with 1 and 0.5 mm, the peak
  loss changed by less than 1%. Do not read a single pressure there.

*A third lattice* in the tube, 0.125 mm from 0.8 diameters upstream of the sphere's
center to 2 downstream, compared with the box of 0.25 mm alone. Two beats are averaged:

=========================  =====================  =====
Quantity                   Change                 Limit
=========================  =====================  =====
Force curve                3.2%                   5%
Velocity, beat             **0.26** (13 mm/s)     0.15
Velocity, systole          0.12 (9 mm/s)          -
=========================  =====================  =====

* The peak force falls from 6.07 to 5.99 mN. The uniform lattices with the same wall
  parameter extrapolate to 5.9 - 6.0 mN.
* The standard error of the two beats is 0.12, too small to explain the change of the
  velocity.

*Live.* 1 mm with a box of 0.5 mm, sphere at rest and part of the wall, alone on the GPU
(``refined_speed.py``). At least 4 ms of flow in a 33 ms frame were required with a
moving sphere, which can only be slower:

=======================================  =======  ===============
Box, in diameters from the sphere's       Nodes    Flow in a frame
center
=======================================  =======  ===============
None                                     135,376  14.3 ms
From 0.75 upstream to 1.25 downstream    181,200  3.8 ms
From 1 upstream to 3 downstream          228,963  3.7 ms
From 1.5 upstream to 6.5 downstream      325,094  3.1 ms
=======================================  =======  ===============

* **The limit is missed** with every box, already at rest. A box that moves with the
  sphere was not built.
* The longest box lowers the error of the force curve from 98% to 18%, and that of the
  velocity from 0.91 to 0.61 (33 mm/s) over the beat and from 0.84 to 0.44 in systole.
  The peak loss falls from 87 to 34 Pa (reference 26 Pa). That is about as good as 0.5
  mm everywhere, in a third of its time (10 s for a beat).

**A quick run of one ejection** (``placements.py``). Can the peak force and the peak
pressure loss follow within seconds after a sphere is placed? The limits were set before
the runs.

* The lattice has 1.2 mm, with 0.6 mm in a box around the sphere and 0.3 mm in a smaller
  one. The wider box holds both discs of the pressure loss. The run starts from rest
  shortly before an ejection, computes 0.28 s of flow, and reads the peaks in its last
  80 ms. The sound speed is 15 instead of 20 m/s, which takes fewer steps.
* The ejection is the strongest of the three in the inflow, which repeats every three
  beats.
* The reference has 0.25 mm everywhere, no eddy viscosity and 20 m/s, and starts 50 ms
  earlier. It blew up with the sphere of 13.5 mm at 175 mm, so that case is compared
  with 0.2 mm.
* The boxes stand at stations every 5 mm along the vessel and are made for the next even
  diameter. One run of the empty vessel for each station and size then serves every
  sphere near the station.

The place is the distance along the vessel, and that from its axis. Of the places where
the boxes fit, the vessel is widest at 125 mm, just past the arch, and narrowest at 245
mm. The share is that of the lumen's section which the sphere covers, and the gap is the
one to the vessel wall. The peaks are those of the reference, and the force is its full
size and not only its part along the vessel. The time is for one quick run alone on the
GPU, with its lattices but without the run of the empty vessel, which takes about as
long:

====  ===================  =====  ===  =====  =====  =========  ==========  ======
Size  Place                Share  Gap  Force  Loss   Error of   Error of    Time
mm                                mm   mN     Pa     force      loss
====  ===================  =====  ===  =====  =====  =========  ==========  ======
10    175 mm               26%    3.9  7.15   27.0   0.0%       +2.9%       8.7 s
10    205 mm               26%    4.4  6.94   26.0   -0.3%      +2.6%       9.2 s
10    177.4 mm             26%    3.8  7.11   27.4   +0.3%      +2.6%       8.6 s
10    175 mm, 2.5 mm off   26%    2.8  7.03   25.2   +0.1%      +3.3%       8.6 s
10    175 mm, 3.25 mm off  26%    2.1  7.17   25.2   +0.4%      +3.4%       8.6 s
10    125 mm               22%    4.6  5.64   19.8   +0.5%      +2.0%       10.9 s
10    245 mm               28%    4.0  8.55   38.4   +1.5%      +4.7%       10.4 s
6     175 mm               9%     5.9  1.79   6.8    +1.0%      +1.7%       6.4 s
12    175 mm               37%    2.9  14.5   56.0   +1.4%      +4.1%       9.4 s
12    245 mm               40%    3.0  18.9   91.4   +2.7%      **+6.1%**   10.9 s
13.5  125 mm               40%    2.9  17.7   63.5   +1.9%      +3.2%       12.1 s
13.5  175 mm               47%    2.1  26.8   105.6  **+5.5%**  **+10.0%**  10.4 s
====  ===================  =====  ===  =====  =====  =========  ==========  ======

======================================================  ===============  =====
Gate                                                    Found            Limit
======================================================  ===============  =====
Largest error of force and loss, 6 and 10 mm            1.5%, 4.7%       5%
The same, 12 mm                                         2.7%, **6.1%**   5%
The same, 13.5 mm                                       **5.5%, 10.0%**  5%
Loss with the shared empty run against its own, 10 mm   0.5%             1%
The same, 13.5 mm                                       0.8%             1%
The same, 6 mm                                          1.0%             2%
Control without the smaller box                         22%, 43%         > 5%
Control with 1 mm everywhere                            59%, 91%         > 5%
======================================================  ===============  =====

* **It holds for 6 and 10 mm at the places tested.** The closest is 10 mm at 245 mm,
  where no sphere off the axis was tested. 12 mm passes at 175 mm and misses at 245 mm;
  13.5 mm passes at 125 mm and misses at 175 mm. Neither the gap nor the share of the
  lumen decides alone: the 10 mm sphere passes with a gap of 2.1 mm, and a share of 40%
  passes at one place and misses at the other. The errors of the loss in the two misses
  are 5.5 and 10.5 Pa.
* The cases planned were 6 mm, 13.5 mm at 175 mm, the first four of 10 mm, and one in
  the arch, which had to move to 125 mm. The others were added after the miss at 13.5
  mm.
* **The coarse lattice is not the cause of the miss** at 13.5 mm. With 0.6 mm in the
  whole vessel and 0.3 mm in the wider box the errors are the same (+5.3% and +9.9%).
* **Finer boxes hold in all five cases tested.** These are 10 mm at 175 mm on the axis
  and 3.25 mm off it, 12 mm at both places, and 13.5 mm at 175 mm. With 1.0, 0.5 and
  0.25 mm the errors are -1.4% to +1.5% for the force and +0.8% to +4.8% for the loss,
  the largest at 13.5 mm. Such a run takes 15 - 18 s.
* **One setting was changed after the first runs.** The constant of the eddy viscosity
  in the smaller box was to be 0.05. With it the run of the 13.5 mm sphere blew up,
  where the flow is fastest in the gap beside the sphere. 0.07 and 0.1 ran through; 0.07
  has the smaller errors and was kept. In the runs that finished with 0.05 the errors
  are -1.4% to -0.3% and +0.3% to +1.7%. With 0.1 the loss misses the limit at 10 mm (up
  to +6.5%).
* **The 13.5 mm sphere at 175 mm is close to blowing up**, although no run with 0.07
  did. The largest speed beside it is 1.15 m/s and still rising when the quick run ends;
  the reference stays below 0.81 m/s. With the finer boxes it swings between 0.98 and
  1.09 m/s.
* The errors of the loss are all positive, so the quick run gives slightly too much.
* The reference is not the limit of refinement: 0.2 mm everywhere lowers the force of
  the 10 mm sphere by 0.8% and its loss by 0.7%, and the limit lies further still. This
  adds to the errors in the table: against 0.2 mm, 10 mm at 245 mm would probably be
  just over the limit, at about 5.5%.
* **Where it works.** The boxes may not reach an opening of the vessel. For 10 mm this
  leaves the stations from 125 to 300 mm of the 381 mm; for 6 mm they end at 325 and for
  14 mm at 275 mm. The openings of the branches are only about 1 mm from the lumen of
  the arch, so there is no quick run in the arch. Along these stations the smaller box
  has 457,000 to 624,000 nodes for 10 mm, which decides most of the time.
* A sphere of 10 mm with a gap of 1.4 mm, less than the live flow allows, blew up in the
  reference and with 0.05, but not with 0.07. There is no reference for its values.
* This is one vessel, one inflow and one ejection that starts from rest. The velocity in
  the wake was not compared.

**The same run in two seconds** (``fast_refinement.py``). The runs above took 6 to 12 s.
Two thirds of each step went into the small kernels that pass the flow from one lattice
to the other, not into the flow. The limit was 5 s from the release of a sphere to both
numbers, for spheres up to 10 mm. ``placements.py`` now uses this code, so the commands
above give the results of this section.

* The lattices act on each other through three kernels instead of seven, with one thread
  for each population that crosses the side of a box.
* Nodes away from walls have their own short kernel. Their upstream nodes are listed once
  for each run of nodes that follow each other, 3% of the nodes, and not for each node:
  the long lists pushed the flow out of the GPU's cache.
* The force and the pressures stay on the GPU until the end of the run.
* The finer lattices hold the cells beside a piece of the centerline, and not all cells
  in an upright box. The first three steps keep the peaks of the force and the loss
  within 0.03%. This one changes the force by up to 0.5% and the loss by up to 1.4%.

The times are medians of five runs alone on the GPU, from merging the sphere into the
vessel wall to both numbers, in a program that has loaded the vessel and compiled the
kernels. If the run of the empty vessel is not there yet, it takes about as long again.
The errors are against
the references of the table above. The columns with 0.3 have the lattices of that table,
those with 0.25 have 1.0, 0.5 and 0.25 mm:

====  ===================  ========  =========  =====  =====  =====  =========
Size  Place                Force     Loss       Time   Force  Loss   Time
mm                         0.3       0.3        0.3    0.25   0.25   0.25
====  ===================  ========  =========  =====  =====  =====  =========
6     175 mm               +0.8%     +1.3%      1.7 s  -1.5%  +0.3%  2.9 s
10    175 mm               -0.3%     +2.4%      2.1 s  -1.4%  +0.6%  4.2 s
10    205 mm               -0.3%     +1.9%      2.1 s  -1.9%  +0.2%  4.1 s *
10    177.4 mm             +0.1%     +2.4%      2.1 s  -1.3%  -0.1%  4.2 s *
10    175 mm, 2.5 mm off   -0.3%     +2.5%      2.1 s  -1.6%  +0.5%  4.2 s *
10    175 mm, 3.25 mm off  -0.0%     +2.6%      2.1 s  -1.6%  +0.5%  4.1 s *
10    125 mm               +0.9%     +2.1%      2.5 s  -1.5%  -0.2%  **5.3 s**
10    245 mm               +1.3%     +3.2%      2.2 s  -1.5%  -0.4%  4.6 s
12    175 mm               +1.2%     +4.0%      2.3 s  -0.5%  +1.4%  4.8 s
12    245 mm               +2.5%     **5.9%**   2.5 s  -0.7%  +0.1%  5.1 s
13.5  125 mm               +2.0%     +3.2%      3.1 s  -0.4%  +0.6%  7.5 s
13.5  175 mm               **5.5%**  **10.3%**  2.6 s  +1.4%  +4.9%  5.9 s
====  ===================  ========  =========  =====  =====  =====  =========

The times with a star are from one run.

* **1.2 and 0.3 mm meets both limits at every place tested up to 10 mm**, with at most
  2.5 s and an error of 3.2%. It misses the 5% for 12 mm at 245 mm and for 13.5 mm at
  175 mm.
* 1.0 and 0.25 mm keeps the 5% in all 12 cases; the closest is 13.5 mm at 175 mm with
  4.9%. It misses the 5 s for 10 mm at 125 mm. Larger spheres had no limit of time. All
  references but that closest one have the same 0.25 mm at the sphere, so the errors
  leave out what 0.25 mm itself is off.
* About 0.9 s of the 2.1 s are setup, in many small parts.
* The empty run that several spheres share changes the loss by 0.5% at 10 mm and 1.7% at
  6 mm, and by 0.4% and 0.8% with the finer boxes. At 13.5 mm it is 0.8% with 0.25 mm.
  With 0.3 mm this check fails (4.7%, limit 1%), but the run with its own boxes, to
  which it compares, is close to blowing up: its largest speed is 1.8 m/s.
* **Large spheres are less stable than before with 0.3 mm.** For 12 mm at 245 mm the
  loss still rises when the run ends, so its error is at least 5.9%. The largest speed is
  then 1.2 m/s, against 0.85 m/s with the upright boxes and 0.8 m/s in the reference.
* The controls still miss: +22% and +40% without the smaller box, +59% and +91% with 1 mm
  everywhere.
* Tried and left out: one kernel for all nodes saved 8% of the stepping, about 5% of the
  run. Not tried: half precision, and a later start from a stored flow.
* The run looks for a failure only at its end: at the speed of the last state and the
  mass balance of the whole run. A disturbance that passes before is not noticed.
* The boxes fit from 120 to 305 mm for 10 mm, to 335 mm for 6 mm and to 280 mm for 14 mm.
  There is still no run in the arch.
* The design follows XLB, the lattice-Boltzmann solver of Autodesk; see below.

Sources of the published values
-------------------------------

* The coupling: Rohde, Kandhai, Derksen and van den Akker, "A generic, mass conservative
  local grid refinement technique for lattice-Boltzmann schemes", Int. J. Numer. Meth.
  Fluids 51 (2006), doi:10.1002/fld.1140. The time shift in the filling is our own.
* The fused kernels and the separate ones for simple nodes: Mahmoud, Salehipour and
  Meneghin, "Optimized GPU implementation of grid refinement in lattice Boltzmann
  method", IPDPS 2024, and https://github.com/Autodesk/XLB (Apache 2.0). No code is taken
  from it.
* Sphere at a Reynolds number of 300: Johnson and Patel, J. Fluid Mech. 378 (1999)
  19-70, and the tables of arXiv:1604.01814, arXiv:2506.06863 and arXiv:2205.05999. The
  low values are in Table 2 of arXiv:2411.00272.
* Sphere at 100: the same tables, and Tian, J. Non-Newtonian Fluid Mech. 257 (2018)
  13-21, for the tube whose wall moves. The length of the wake also from Table I of
  arXiv:1608.04658, which quotes Johnson and Patel (0.88).

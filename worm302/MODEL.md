# The model of version 16

Read out of the code. Voltages, currents and strengths have no units. Time step 25 ms. Values in brackets or as a range cover the eight parameter sets used.

## A. Neurons (302)
Output: o_i = 1 / (1 + exp(-g_i (v_i - th_i + d_i))), with g_i = 5, and 5 x 2.16 = 10.8 for the ten command neurons (AVA, AVB, AVD, AVE, PVC).
Voltage: v_i <- V_i + (v_i - V_i) exp(-dt G_i / tau_i), where
G_i = 1 + sum_j w_ij o_j + sum_j g_ij, and
V_i = [0.2 + I_i + sum_j e_ij w_ij o_j + sum_j g_ij v_j - a_i] / G_i. e_ij = 1 for an exciting connection, -0.5 for a calming one.
Fatigue: da_i/dt = (b o_i - a_i) / ta, b = 2.83, ta = 3.0 to 3.4 s.
Threshold: th_i = 0.3 x T_c x j; time constant: tau_i = tau x S_c x j (at least 0.1 s), tau = 2.1 to 2.4 s. Command, motor and head motor neurons take 0.014 to 0.017 s instead (one selected value for all). T_c and S_c are per class (119 classes: left and right, dorsal and ventral, and numbered partners together); j is a fixed individual difference, exp(0.1 N(0,1)), drawn once per worm and neuron or connection.
PLM and PVM take the class value S of ALM (set by hand).

**Chemical connections (3,671 cell pairs).** w_ij = (E if exciting, H if calming) x O_c(j) x j x n_ij^p / sum_k n_ik^p, with n_ij the contact count from j to i, p = 0.44 to 0.46, E = 0.545, H = 1.05, O_c the output strength of the sending class. So each neuron's input counts are shares of its own total. 15.7% are calming.
**Electrical connections (1,093 pairs).** g_ij = 0.049 x sqrt(P_c(i) P_c(j)) x j x n_ij / sqrt(n_i n_j), n_i the total of neuron i.
**Noise.** Every neuron: exponentially correlated, size 0.019 to 0.021, 0.15 s. Command neurons besides: size 0.095, 16 s.
**Command neurons' own terms.** Feedback of their own output averaged over 3 to 4 s: x 0.84 (AVB, PVC), x 0.135 to 0.153 (AVA, AVD, AVE). Plateau: strength 0.137 (backward) and 0.067 to 0.092 (forward) x s(20 (o - 0.91 to 1.27)), wearing off over 3.8 s; with an onset of .91 or higher it is almost never reached.

## B. Monoamines (17 receptors; Bentley 2016)
dop-1, dop-2, dop-3, dop-4, lgc-53 (dopamine); octr-1, ser-3, ser-6 (octopamine); mod-1, ser-1, ser-4, ser-5, ser-7 (serotonin); lgc-55, ser-2, tyra-2, tyra-3 (tyramine).
For receptor r: dm_r/dt = (mean output of its senders - m_r) / t_r. The threshold of every neuron that carries r falls by A_r m_r, all receptors added: d_i = sum_r A_r m_r. A_r (-0.76 to 0.69) and t_r (0.5 to 255 s) are selected; mod-1, lgc-53 and lgc-55 can only calm. No neuropeptides.

## C. The hand-made lines (42; table in LINES.md)
A line adds the current s x u(t) to each of its targets; x(t) is the mean output of its source cells, x30 its running average over 30 s, D its running spread over 30 s, f the floor or threshold.
- rise: u = max(0, x - x30 - f D)
- two-way: u = x - x30
- level: u = x - f (either sign)
- slow, n seconds: u = max(0, x_n - f), x_n the running average of x over n s
- memory, 60 s: u = x_60 - f (either sign)
**Outside the network, because the gut is not modelled:** a current of 2 into RIS while the worm is on food and its hunger is under 0.3; a current of 1.5 into AVL and DVB during 1 s of every 47 s (not while backing up, and the clock stops while hunger is .9 or more).

## D. Feeling the body's bend
k_m is the bend at joint m (24 joints, 1/mm, dorsal positive), divided by 10. Added by hand after Wen 2012; the strengths of B, A and head cells were selected.
- 18 B motor neurons (DB, VB): +3.5 to 3.75 x the mean bend of the 5 joints ahead of their own muscles (200 um), signed by their side. The selected value was 14.2 to 15 and is multiplied by 0.25 by hand.
- 21 A motor neurons (DA, VA): +1.58 x the 5 joints behind.
- 13 head motor neurons (SMD, RMD, SMB): -1.1 to -2.0 x the first 7 joints.
- A and B cells feel it through a gate s(10 (c - 0.5)), c the output of their own command neurons weighted by their contacts with them; half a percent stays without the gate.
- Six tail cells (DA8, DA9, VA9 to VA12) besides: -12 x gate x the mean bend of the last 7 joints (set by hand).
- DVA: +0.22 to 0.28 x the mean size of the bend.

## E. Senses
Current into a sense cell: 9.56 x signal x N_c (selected per class). Each signal carries noise of 0.05. Signals come from the place on the body where the cell sits.
- Food smells A and B (AWCL, AWCR), salt (ASEL up, ASER down), CO2 (BAG): change against the last 5 s relative to the level, tanh(12 change / (level + 0.02)) for smells, 12 and 1 for salt, 3 and 0.1 for CO2. Temperature (AFD): tanh((T - average over 10 s) / 0.05), sensor noise 0.005 degrees.
- Scent of other worms (ASK, ADL, ASI): level, tanh(c/2). Repellent (ASH, AWB, ADL). Light (ASJ, ASK, ASH, AWB): on within about 4 mm of the lamp.
- Oxygen: high (URX, AQR), tail (PQR); the low-oxygen signal into BAG is switched off so that BAG carries CO2 only.
- Touch: nose (ASH, FLP, OLQ, IL1), front (ALM, AVM), tail (PLM, PVM), harsh (PVD, FLP). In the touch test the signal is given to these cells for 0.5 s, without a push on the body.
- Food under the head (CEP, ADE) and at mid-body (PDE): tanh(2 food). Eating (NSM).

## F. Muscles and body
95 body-wall muscles. Pull of a muscle = clamp(4.05 x the mean output of its motor neurons, weighted by neuromuscular contact shares, GABA neurons counted negative; 0 to 1); the muscles of one side at one body row are averaged. The active state follows within 0.1 s.
Body: 1 mm, 25 stiff segments, 24 joints, in the plane. Preferred bend = 20 per mm x (dorsal - ventral). Bending stiffness 0.095 uN mm2, drag 128 across and 3.2 along the body (uN s / mm2), force balance without inertia. Pumping follows the pharynx muscles' drive within 0.5 s.
Both drag values are Boyle 2012's (3.2 and 128 x 10^-3 kg/s for the 1 mm worm, the same as 3.2 and 128 uN s / mm2 per length). The bending stiffness follows Fang-Yen et al. 2010 and has **not yet been checked against the paper**.

## G. Plate
50 x 50 mm, grid of 128 x 128 (0.39 mm), diffusion and loss solved exactly once a second with closed walls. Diffusion (mm2/s): smells 1 (a guess, for agar), CO2 16, scent 0.02, salt 0.0015. Three lawns, radius 2 to 5 mm, with a thicker rim. The plate has stood 10 to 60 minutes. A grid cell of food is eaten bare in about 20 s of steady eating (a guess, far too fast). Oxygen 21% minus 8 x lawn thickness; a temperature slope of 0.05 degrees per mm.

## H. Selection (`build.py`)
- 32 parameter sets, 160 generations, seed 63, no gradients, no learning. Start: the eight best sets of an earlier build (start49b) and mutated copies of them.
- Each generation: every set runs 8 worms intact on a bare plate for 225 s, read from 45 s; the same with 6 single cell removals and 4 double or larger ones ran along but were NOT scored in this build.
- Score = 1.5 x (event rates and lengths of forward, backward and stopped stretches of intact worms, against Rakowski 2013) + backs up + 1.5 x crawl (speed, one to two body waves, bend) + turn. Touch and smell were not run. Their weight in the sum was 0.
- Kept: the best 8 of 32 by mean score over all generations they were measured in, less 0.3 / sqrt(number of measurements). The other 24 are children of those: 40% mix two parents value by value, the rest copy one. Mutation, log scale: 80% of children 8% of values by a factor exp(0.35 N), 20% of children 20% of values by exp(0.8 N); single constants and monoamine values twice as often.
- The `turn` term reached its top value (1.0) early and then added no pressure; it had failed its own control (shuffled headings scored higher).
- **Earlier history:** the founders came from builds scored with the removal data of Rakowski 2013 at weight 4 (`start49b.npz`, 75 generations by its own log, itself from two still earlier builds). So the brain is not independent of that table.
- **Selected:** 6 values for each of 119 classes (output, threshold, time constant, sense gain, electrical strength, set activity; the last only matters when learning is on), 17 strengths and 17 times of the monoamines, and 38 single constants, of which 11 only matter for learning, which is off.
- **Fixed, not selected:** contact counts, signs (Fenyves 2020 and CeNGEN, with six groups set by hand), who carries which receptor, the muscle table, body and plate, output steepness 5, rest 0.2.
- **Set by hand afterwards:** all 42 lines, the factor 0.25 on the B cells' bend feeling, the tail cells' term, the PLM and PVM time constants, the RIS current and the defecation clock.
- **The eight sets are one family.** The worms use the eight best sets in turn. They descend from the same parents: single constants nearly the same, 76 to 80% of the per-class values identical to the best set's, correlations of the logarithms .98 to 1.00 (monoamine strengths .70 at the lowest). They are eight variants of one brain, not eight brains.

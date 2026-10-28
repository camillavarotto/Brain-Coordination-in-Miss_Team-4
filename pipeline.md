# Pipeline: ALM–wM2 coordination during Hit and Miss trials

## 1. Validate the data

- Count the number of Hit and Miss trials.
- Check the number of neurons recorded in ALM and wM2, and their firing rates.
- Exclude invalid trials according to the Ghaderi methods (e.g., early licks).

## 2. Define the analysis window

Start with the **last 800 ms of the delay period in quiet trials**.

Later, test other windows (e.g., last 200 ms) to investigate whether the results depend on the selected time period.

## 3. Calculate spike-triggered population rate (stPR) for cross-area coupling

Following Bimbard et al., calculate cross-area coupling profiles for subpopulations of ALM and wM2, initially using Hit trials.

**How stPR works**

1. Bin each neuron's spikes into 1 ms bins to obtain its activity over time.
2. For a neuron (i) in area A, calculate the subpopulation activity of all other neurons in area B by summing their activity after subtracting each neuron's mean firing rate.
3. Align this population activity to the spikes of neuron (i), and average it over the neuron's spikes at different time lags.
4. Normalize the result by the number of spikes of neuron (i) and the mean activity of the population.

The resulting stPR profile describes whether the population tends to be more or less active than usual around the spikes of neuron (i).

The formula is:

$$
c_{i,\tau} =
\frac{1}{|f_i|}
\int f_i(t+\tau)
\frac{\sum_{j \ne i} [f_j(t)-\mu_j]}
{\sum_{j \ne i} \mu_j}
\, dt
$$

where:

- $f_i(t)$: Activity of neuron $i$ over time.
- $f_j(t)$: Activity of another neuron $j$ over time.
- $\mu_j$: Mean activity of neuron $j$.
- $|f_i|$: Total number of spikes fired by neuron $i$.
- $\tau$: Time lag between the spikes of neuron $i$ and the population activity.

**Extract two measures for each neuron:**

- **Coupling strength:** the stPR value at zero lag, (c\_{i,0}).
- **Coupling delay:** the centre of mass of the low-passed coupling profile, following the paper's definition. Negative delay means the neuron leads the population; positive delay means it follows (see Section [Coupling delay](#6-plot-coupling-delays)).

Summarize coupling strength across neurons using the median.&#x20;

## 4. Test whether coupling exists in Hit trials

Compare the observed coupling strength against a suitable null distribution.

- Shuffle the correspondence between ALM and wM2 trials, preserving within-trial activity.&#x20;

Idea of shuffling is to create a hypothetical dataset where the activity in the two regions is no longer paired from the same trial, while preserving the activity within each trial (they will still contain the evoked-response).

- Recalculate coupling for many shuffles to generate a null distribution.
- Compare the observed coupling statistic with the null distribution.

This tests whether the observed coupling exceeds what is expected under the chosen null model. The shuffle must be designed carefully to account for shared task-locked activity.

Optionally, compare delay-period coupling with a pre-event baseline. This addresses whether coupling changes during the delay, which is a different question from whether coupling exceeds the shuffled null.

## 5. Compare Hit and Miss trials

Compare the same coupling measures between Hit and Miss trials.

- **Unequal trial counts:** use balanced subsampling or another method that accounts for differences in estimation precision.
- **Firing-rate differences:** although the paper describes its coupling measure as uncorrelated with firing rate, check firing rates and spike counts in both conditions. This property does not guarantee that all estimates are unaffected by differences in firing rate or sampling precision.
- **Behavioral differences:** Hits involve a lick whereas Misses do not. Quiet-trial selection and the delay window help, but movement preparation and other behavioral differences may still influence the results. Other time windows can be explored as a sensitivity analysis.
- **Reliability:** check whether the coupling estimates remain consistent across trial subsets or repeated resampling.

Test the Hit–Miss difference directly; a significant result in one condition and a nonsignificant result in the other does not by itself establish a significant difference.

Start with one session as a proof of concept. If the analysis is extended to multiple sessions or animals, account for the fact that neurons recorded in the same session are not independent biological replicates.

## 6. Couplind delays

The coupling delay of each neuron is the center of mass calculated from the low-passed filtered coupling profile, whose formula is:

$$
d =
\frac{\sum^{t_2}_{t=t_1} F(t)*t}{\sum^{t_2}_{t=t_1} F(t)}
$$

where, $$F(t)$$ is the filtered profile normalized between 0 and 1, and $$t$$ is the lag in milliseconds.
- Negative delay: the neuron leads the population.
- Positive delay: the neuron follows the population.
- Delay near zero: the profile's centre of mass is near zero lag.

## References

[Bimbard et al. 2026](https://doi.org/10.64898/2025.12.20.695676)
[Ghaderi et al. 2026](https://doi.org/10.1038/s41467-026-73622-y)
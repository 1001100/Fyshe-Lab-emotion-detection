# Notes on "Do Large Language Models Have 'Emotion Neurons'?"

This repo holds an early prototype I worked on in the Fyshe Lab, based on the paper
[Do Large Language Models Have "Emotion Neurons"? (Lee et al., ACL Findings 2025)](https://aclanthology.org/2025.findings-acl.806.pdf).
The goal was to recreate the general steps of their neuron identification method
(counting activations, normalizing, L1 normalization, and entropy) so I could better
understand what the method is actually measuring. It was used more as a thought
experiment than a full replication, and working through it is how we came across the
main concern described below.

**Note:** these are informal notes, not a formal critique. The concern is based on our
reading of the method as it is written in the paper. We have not run an experiment to
confirm it yet.

---

## What the code does

`main.py` runs Qwen2-7B-Instruct as a sentiment classifier (Positive, Neutral, Negative)
that responds in JSON, on a couple of example sentences. It puts hooks on the output of
each of the 28 decoder layers and passes what it collects through `neuron_activation.py`:

1. `percent_activations` marks the highest valued unit in each layer for each input, then
   finds how often each unit was the highest across all inputs
2. `L1_normalization` normalizes those values within each layer
3. `entropy` calculates one entropy value for each layer

The steps follow the same structure as the paper, but it is a simplified version and
not an exact replication. The main differences are:

| | Paper | This prototype |
|---|---|---|
| Model | Llama-3.1-8B / 70B-Instruct | Qwen2-7B-Instruct |
| What's measured | FFN neurons (inside the MLP, after activation) | Decoder layer outputs (3584 dim residual stream) |
| Token positions | Counted over tokens (T_e) | One vector per input (last step of generation) |
| "Activated" | Output > 0 (`max(0, ·)`) | Only the single highest unit in the layer |
| Normalization | f_{u,e} / T_e, then L1 across the 6 emotions for each neuron | Divided by number of inputs, then L1 across units in a layer |
| Entropy | Per neuron, across emotions | Per layer, across units |
| Selection | Lowest entropy 1% of neurons | Not implemented |
| Labels | 6 emotions, ~294k synthetic dialogues | 3 sentiment classes, 2 example sentences |

---

## Main concern: words are given the emotion of the sentence

The paper labels its data by dialogue, where each dialogue has one of six emotions.
But neuron activations are counted by token. From Section 3.4:

> "For each FFN layer neuron n_u, we calculate how often it is activated (max(0, ·)) when
> sentences labeled with a given emotion e are provided, denoting this count as f_{u,e}."
>
> "Let T_e be the total number of tokens labeled with emotion e."

The paper does not explain how individual tokens are labeled with an emotion. The only
way this makes sense with their data is if every token takes the label of the sentence
it is in.

### Why this is a problem

For example, take two sentences that are almost the same:

| Sentence | Label | Tokens, as labeled by the method |
|---|---|---|
| "It is a great day" | happiness | it, is, a, **great**, day → happiness |
| "It is not a great day" | sadness | it, is, **not**, a, **great**, day → sadness |

The word "great" is labeled happiness in the first sentence and sadness in the second,
even though the word itself has not changed. Only the meaning of the sentence changed,
because of "not". Since emotion expression is compositional and depends on the
structure of the sentence, labeling every word with the sentence emotion means the
method ends up measuring which words show up in which emotion, and not which neurons
respond to the emotion of the sentence.

This can lead to a few issues:

1. **Neurons that respond to words can look like emotion neurons.** The dataset uses
   explicit emotion expressions, so sentences with negation are probably not common.
   A neuron that only fires on the word "great" would mostly see it in happy dialogues,
   get a low entropy, and be selected as a happiness neuron.

2. **Neurons for grammar can be labeled as emotion.** A neuron that responds to "not"
   would be counted toward whatever emotions negated sentences usually have.

3. **Neurons that do encode the sentence emotion get diluted.** A neuron that responds
   to the overall emotion of the sentence may only activate once the meaning is clear.
   Since its activations are pooled together with neutral tokens like "it", "is", and
   "a", it could score worse than a neuron that just responds to emotion words.

### How this affects the rest of the paper

The paper uses the same set of identified neurons for RQ2 and RQ3, where the neurons are
masked and the model is asked to output an emotion label. If the selected neurons are
mostly responding to emotion words, masking them would also make it harder for the model
to output those words, so accuracy would drop either way. Because of this, the
evaluation does not show whether the model lost its understanding of emotion or just
some of its emotion vocabulary.

The paper also does not compare against masking a random set of neurons of the same
size, so it is hard to tell if the smaller drops in accuracy are actually from emotion.

---

## How this could be tested

One way to test this is with pairs of sentences that use the same emotion words but have
different meanings:

| Positive | Negated |
|---|---|
| It is a great day | It is not a great day |
| I'm so happy right now | I'm not happy right now |

For each pair, look at the activations of the identified happiness neurons at the
emotion word ("great", "happy"):

- If the activations are about the same in both, the neurons are responding to the word
- If the activations are lower after "not", the neurons are responding to the meaning

Other things that would help:
- Compare against masking random neurons
- Compare the causal model (which outputs the label as text) to a sequence
  classification model with the same layers and weights, since the only difference is
  the last head. If the effect only shows up when the model has to generate the label
  word, that would support the concern above.

---

## Caveats

- Some parts of the paper are not fully explained, like which token positions are
  counted and how answers are taken from the generated text.
  
- This is a concern about what the method is able to tell apart, not a claim that the
  paper's results are wrong. The experiment above would show which explanation is right.

## Related reading

- Tang et al. (2024), the neuron method this paper is based on:
  https://aclanthology.org/2024.emnlp-main.191.pdf
- Perturbation based approach: https://aclanthology.org/2025.findings-emnlp.625.pdf
- https://arxiv.org/abs/2508.15875

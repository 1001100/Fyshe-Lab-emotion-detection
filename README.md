https://aclanthology.org/2025.findings-acl.806.pdf

Notes on "Do Large Language Models Have 'Emotion Neurons'?"

This repo contains a minimal replication of the neuron-identification method from Lee et al., ACL Findings 2025, plus some notes on a methodological concern we ran into while working through it.

Status: these are working notes, not a formal critique. The concern below is a hypothesis about what the method can and can't distinguish. We haven't yet run the experiment that would confirm or rule it out (see "How to test it").

What we replicated
Neuron identification: activation counting per emotion, normalization by token count, L1 normalization across emotions, entropy-based selection of the lowest-entropy 1%
Model: Qwen2-7B (the paper uses Llama-3.1-8B-Instruct and Llama-3.1-70B-Instruct, so this is a cross-model replication, not an exact one)
Data: 
The main concern: words inherit their sentence's emotion

The paper's data is labeled per dialogue (one of six emotions), but neuron activation is counted per token. From Section 3.4:

"For each FFN layer neuron n_u, we calculate how often it is activated (max(0, ·)) when sentences labeled with a given emotion e are provided, denoting this count as f_{u,e}."

"Let T_e be the total number of tokens labeled with emotion e."

The paper doesn't say how individual tokens get an emotion label. The only reading consistent with the data is that every token inherits the label of its sentence.

Why that's a problem

Take two sentences that differ by one word:

Sentence	Label	Tokens, as labeled by the method
"It is a great day"	happiness	it, is, a, great, day → happiness
"It is not a great day"	sadness	it, is, not, a, great, day → sadness

The word "great" gets tagged happiness in one sentence and sadness in the other. The word didn't change, only the sentence's meaning did. Because the method sums activations over tokens, it ends up measuring which words show up in which emotion's dialogues, not which neurons respond to emotional meaning.

That creates a few failure modes:

Word detectors look like emotion neurons. The dataset is built from explicit emotion expressions, so negated or indirect phrasings are probably rare. A neuron that just fires on "great" will see that word mostly in happy dialogues, get low entropy, and be selected as a "happiness neuron," even though it's a lexical detector.
Grammar can get mislabeled as emotion. A neuron that responds to negation ("not") gets credited to whatever emotions negated sentences tend to carry.
Real meaning-level neurons get diluted. A neuron that tracks the sentence's actual emotion might only fire once the meaning is resolved. Its signal is averaged with every neutral token ("it", "is", "a"), so it can score worse than a simple word detector.
Why it carries through the whole paper

The paper says the same neurons are "employed in subsequent analyses for RQ2 and RQ3." Those analyses mask the neurons and measure whether the model can still output the correct emotion label. If the selected neurons are word detectors, masking them would also hurt the model's ability to produce emotion words, so accuracy drops either way. The evaluation can't distinguish "the model lost its understanding of emotion" from "the model lost some emotion vocabulary."

A related gap: the paper doesn't report a random-neuron masking baseline (masking an equally sized random set of neurons), so it's hard to tell whether small drops are emotion-specific.

How to test it

The cleanest test is minimal pairs: sentences that share the same emotion words but differ in meaning.

Positive	Negated
It is a great day	It is not a great day
I'm so happy right now	I'm not happy right now
<!-- TODO: add more -->	

For each pair, record the activations of the identified "happiness neurons" at the emotion-word token ("great", "happy"):

Similar activation in both → the neurons respond to the word, not the meaning.
Lower activation after "not" → the neurons track compositional meaning.

Further checks:

Compare against a random-neuron masking baseline
Compare masking effects on a generative setup (model outputs the label word) vs a sequence-classification head on the same backbone. If the effect only appears when the model has to generate the label word, that supports the lexical explanation.
Caveats
The paper is underspecified in places (which token positions are counted, how answers are parsed from generated text), so some of this depends on reading the method as written. Their code, if released, would settle it.
Our replication uses a different model than the paper.
This is a concern about what the method can distinguish, not a claim that the paper's results are wrong. The minimal-pair experiment is what would show which explanation holds.
Related reading
Tang et al. (2024), the language-specific neuron method this paper adapts: https://aclanthology.org/2024.emnlp-main.191.pdf
Perturbation-based approach: https://aclanthology.org/2025.findings-emnlp.625.pdf
https://arxiv.org/abs/2508.15875

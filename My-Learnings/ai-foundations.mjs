const content = [
`01.01 01.02 01.12|How a store becomes a vector|A sales record changes shape as you add products, stores and weeks
Scalar|30 is one measurement, such as the number of drinks Store A sold this week.
Vector|[30, 40] records drinks and snacks in that order. Store B reports [60, 80].
Matrix|Stack both rows to form a 2 × 2 matrix. Each column must refer to the same product in both stores.
Tensor|Stack 12 weekly matrices. The resulting tensor has shape [12 weeks, 2 stores, 2 products].
A language model can use the same three axes for batches, tokens and embedding features.
An axis gives a number its meaning. Swapping drinks and snacks in one row changes every comparison. A tensor is a general array, so scalars and vectors are also tensors.
#
01.02 01.03 01.17|A dot product turns quantities into revenue|Multiply corresponding entries and add the results
Quantities|Store A sells 30 drinks at $2 and 40 snacks at $3. Write the price vector in the same order as the sales vector.
Revenue|[30, 40] · [2, 3] = 30 × 2 + 40 × 3 = $180. Store B sells twice as much and earns $360.
Transformation|Multiply the store matrix by the price vector to obtain both revenues in one operation. A neural layer learns similar weights.
Two proportional sales rows cannot reveal both unknown prices. You need a different product mix.
To solve Xp = r, the columns of X must contain enough independent information. Here the second row is twice the first, so the rank is one. A third store selling only drinks would identify the drink price, then the snack price.
#
01.01 01.14 11.04|Which stores sell the same product mix?|Distance measures the gap in sales volume and mix. Cosine compares direction
Length|Store A sells [30, 40]. Its Euclidean norm is √(30² + 40²) = 50. Divide by 50 to get the unit vector [0.6, 0.8].
Two matches|B sells [60, 80] and C sells [40, 30]. Cosine divides the dot product by both lengths. A and B score 1.00. A and C score 0.96.
Decision|For a similar product mix, choose B. For a nearby sales point, C is closer. Its distance from A is √200, compared with 50 for B.
Choose the similarity measure that fits the business question.
A and C give (30 × 40 + 40 × 30) / (50 × 50) = 0.96. A cosine of zero means perpendicular vectors, and −1 means opposite directions. The zero vector has no direction. Unit vector entries are not market shares.
#
11.04 11.05 11.06|How vectors help RAG find a refund policy|Retrieval-augmented generation (RAG) gives a model relevant passages before it answers
Index|Split policies into passages. Store each passage with its source, effective date and a vector that represents its text.
Search|Encode “Can I return a damaged carton?” in the same vector space. Rank the passages the employee can access by cosine similarity.
Generate|Give the model the strongest passages. Ask it to cite the applicable rule or say when the evidence is insufficient.
A high similarity score can locate a policy. The policy text determines the answer.
The repository demo uses TF-IDF, which weights words by their frequency and rarity across documents. A learned embedding can also match related expressions such as damaged goods and broken cartons. The demo extracts text locally. A deployed version can use a language model to write the response.
#
11.06 11.07 11.10|A retrieval score is only the first check|Suppose the unit query vector is [1, 0]. Its cosine with each unit passage vector equals the first entry
Returns policy|[0.96, 0.28] scores 0.96. Its text allows a damaged carton claim within seven days if the buyer supplies a photo.
Delivery guide|[0.60, 0.80] scores 0.60. It covers late shipments. A top-1 search returns only the returns policy.
Answer check|“You have seven days” omits the photo requirement. A complete answer gives both conditions and cites the policy.
If the policy never mentions opened cartons, the assistant should flag that gap.
These two-dimensional vectors and policy terms are fictional. For a real test, label the passages that contain the answer. Measure how often the first k results include them. Then inspect whether every generated claim has support. Hybrid search combines keywords with vectors, and a reranker can rescore candidates.
#
01.04 01.05 01.08 01.18|How a forecast learns from one mistake|A model predicts 2w cases. The actual order contains 10 cases
Loss|At w = 3, the forecast is 6. Squared error L = (2w − 10)² = 16. A derivative tells us how the loss changes near this weight.
Chain rule|Multiply the outer derivative by the inner derivative. Here dL/dw = 2(2w − 10) × 2 = −16 at w = 3.
Update|With learning rate 0.1, the next weight is 3 − 0.1 × (−16) = 4.6. The new forecast is 9.2 and the loss falls to 0.64.
Gradient descent subtracts a step proportional to the gradient. A large step can overshoot.
The gradient collects partial derivatives for all parameters. This bowl-shaped loss is convex, so a local minimum is global. Neural losses can have many valleys. Automatic differentiation records the operations and applies the chain rule to them.
#
01.06 01.07 01.22|What does a delivery delay tell us about risk?|Bayes’ theorem updates the probability of a stockout when new evidence arrives
Prior risk|Of 1,000 orders, 100 lead to stockouts. Before seeing the delivery status, the estimated risk is 10%.
Evidence|60 of those 100 stockout orders arrive late. Another 90 orders arrive late without causing a stockout.
Updated risk|Among 150 late orders, 60 lead to stockouts. The conditional probability is 60 / 150 = 40%.
The share of stockouts with delays is 60%. The share of delays with stockouts is 40%.
Bayes gives P(stockout given delay) = P(delay given stockout) × P(stockout) / P(delay). A yes-or-no event follows a Bernoulli model. A stochastic process models a sequence of uncertain states, such as daily stock levels after random deliveries and demand.
#
01.15 01.16 01.06|What does a typical store sell?|Five stores sold 8, 9, 10, 11 and 62 cases yesterday
Center|The mean is 100 / 5 = 20 cases. The median is 10. One large store pulls the mean above the sales of four stores.
Spread|Variance averages squared deviations from the mean. Its square root, standard deviation, measures spread in cases.
Sampling|Sample small and large stores from each region. A survey of flagship locations alone could inflate a regional forecast.
Inspect the distribution before using one average to set every store’s order.
A probability distribution describes possible outcomes and their probabilities. Population variance here is 442 cases squared, so the standard deviation is about 21 cases. For an unbiased sample variance use n − 1. Correlation measures association. Warm weather can raise both cold drink sales and ice sales without either causing the other.
#
01.09 01.13 03.05|Why confident mistakes cost more|A model assigns a probability to the delivery outcome that actually occurs
Information|A rare outcome carries more surprise. Entropy averages surprise across possible outcomes. A fair two-way outcome has one bit of entropy.
Log loss|If the model gives the true outcome probability 0.9, its loss is −ln(0.9) ≈ 0.105. At 0.1 the loss rises to about 2.303.
Stability|Before softmax, subtract the largest score from all scores. The probabilities stay the same and the exponentials avoid overflow.
Language models use cross-entropy to penalize low probability on the correct next token.
Entropy uses a distribution’s own probabilities. Cross-entropy evaluates predictions against the target distribution. The base of the logarithm sets the units. Use natural logs for the two log losses on this slide and base two for bits.
#
01.10 01.11 01.03|How PCA compresses store data|A retailer tracks 500 product features, many of which move together
Projection|Project each centered store vector onto a direction. The result gives one coordinate along that direction.
PCA|Principal component analysis finds perpendicular directions that capture the most variance. A first component might reflect overall store size.
SVD|Singular value decomposition factors a matrix into directions and strengths. Keeping the largest strengths gives a lower-rank approximation.
Test the compressed data on a real task. A rare stockout signal may have little variance.
For centered X = UΣVᵀ, the columns of V are principal directions. Multiply X by the first k directions to obtain k features. Standardize features first when units differ materially. Fit that transformation on training data only.
#
01.19 01.20 01.21 01.22|Patterns across time and store networks|Different questions call for different representations
Cycles|Complex numbers encode magnitude and phase. A Fourier transform separates a daily sales series into frequencies, revealing weekly cycles.
Connections|A graph represents stores and depots as nodes and delivery routes as edges. Edge weights can represent travel time.
Transitions|A Markov model assigns probabilities to the next state given the current one. It can estimate how often low stock becomes a stockout tomorrow.
A planner can use weekly peaks to schedule deliveries and the route graph to choose a depot.
The imaginary unit satisfies i² = −1. Magnitude describes the strength of a cycle, and phase tells you when its peak occurs. The Markov assumption is useful only when the chosen state captures the history that matters. Include incoming deliveries if they affect tomorrow’s risk.`,
`02.01 02.07|Which learning problem are you solving?|Decide what information the model receives and how you will judge success
Supervised|Use past inputs and known outcomes. Predict cases sold with regression or predict a stockout with classification.
Unsupervised|Find structure without outcome labels. Group stores by sales mix and check whether the groups need different assortments.
Reinforcement|An agent learns from rewards over time. A simulator can reward fulfilled orders and penalize waste or lost sales.
A replenishment forecast predicts demand. A replenishment policy chooses how much to order.
Phase 09 studies reinforcement learning. A forecast can feed a rule or optimizer without an agent. An agent becomes useful when today’s decisions change future stock, costs and rewards.
#
02.02 02.03|Linear and logistic regression answer different questions|A planner needs a quantity forecast and a warning about possible shortages
Linear regression|A fitted line predicts cases = 100 + 5x. If x represents $100 units of advertising, spending $2,000 gives x = 20 and a forecast of 200 cases.
Logistic regression|A weighted score z becomes a probability through the sigmoid function 1 / (1 + exp(−z)). A score of 0 gives a probability of 0.5.
Decision rule|A 0.35 risk triggers a warning at a threshold of 0.30. At 0.50 the same order receives no warning.
Choose a threshold using the cost of a missed stockout and the effort of investigating a false alert.
The intercept estimates the outcome at x = 0. The slope is an association in this fitted model. A causal claim about extra advertising needs stronger evidence. Check calibration by comparing predicted risks with actual event rates.
#
02.04 02.11 02.10|How decision trees combine business rules|A tree splits training examples into groups with more similar outcomes
Single tree|A first split asks whether supply covers two days. A second checks whether a promotion starts tomorrow. Each leaf predicts demand or risk.
Random forest|Train many trees on resampled rows and random feature subsets. Average their predictions to reduce sensitivity to one sample.
Gradient boosting|Add trees in sequence. For squared error, the next tree learns the remaining errors, such as repeated underestimates during promotions.
Compare all three on the same future weeks. Extra complexity has to improve the forecast.
A tree learns thresholds from the training data. A very deep tree can memorize a rare store. Forests reduce variance when trees make different errors. Boosting uses a learning rate to limit each tree’s contribution.
#
02.05 02.06 02.07 02.14|Four ways to classify or group records|Choose a method whose assumptions fit the available data
K-nearest neighbors|Estimate a new store’s demand from its closest peers. Scale features first so floor area does not overwhelm smaller measurements.
K-means|Assign stores to the nearest center, then recompute centers until they stabilize. Use the groups to review assortments.
Support vector machine|Find a boundary with a wide margin between labeled classes, such as damaged and intact packages.
Naive Bayes|Estimate a ticket category from word counts. It treats words as conditionally independent given the category.
K in KNN counts neighbors. K in K-means counts groups. Phase 11 retrieval also searches for neighbors.
A support vector machine can use a kernel to learn curved boundaries. Naive Bayes combines a class prior with feature likelihoods. For a support inbox, words such as refund and receipt provide evidence for a billing class.
#
02.08 02.18 02.13 02.21|What could the model know at order time?|A forecast runs at 8 a.m. on Monday. Every feature must exist by then
Engineering|Create a trailing seven-day sales average ending Sunday. Add the scheduled promotion and available stock.
Selection|Drop duplicate inputs and compare validation performance with and without each candidate. Monday’s final sales would leak the answer.
Pipeline|Fit missing-value rules and scaling on the training data. Apply those same stored transformations at prediction time.
A feature store can share definitions across training and production. Time stamps keep future values out.
Training-serving skew occurs when a live feature differs from its training version. A common example is a seven-day total in training and a seven-day average online. Compare feature values for the same store and timestamp before release.
#
02.09 02.12 02.15|A fair forecast test follows the calendar|Use the future only to evaluate decisions made in the past
Training|Fit model parameters on weeks 1–70. Use a simple baseline, such as the same weekday last week.
Validation|Use weeks 71–85 to select hyperparameters such as tree depth. For rolling cross-validation, move the cutoff forward and repeat.
Testing|Freeze the chosen pipeline. Evaluate once on weeks 86–100 to estimate performance on unseen demand.
A random split can let tomorrow’s seasonal pattern influence yesterday’s forecast.
For independent records, a 70/15/15 split is one option. For time series, keep order and match the forecast horizon. Add a gap when outcomes arrive late. Repeatedly choosing settings on test results turns the test into validation data.
#
02.10 02.12|Training and validation errors reveal different problems|Illustrative store classification results use the same split for every model
Model A|60% training accuracy and 58% validation accuracy. If a simple baseline reaches 70%, check for underfitting or missing inputs.
Model B|99% training accuracy and 65% validation accuracy. The 34-point gap suggests overfitting. Try a shallower tree or more representative data.
Model C|92% training accuracy and 90% validation accuracy. This model generalizes best of the three on the validation set.
High bias can miss a stable pattern. High variance makes predictions depend too much on the training sample.
Recheck class balance and data leakage before attributing the gap to model complexity. Use the untouched test period only after selecting a model. A small gap alone cannot establish that a model is useful.
#
02.09 02.17|How can 98.6% accuracy hide most stockouts?|In 10,000 orders, 200 stockouts occur. The model raises 100 alerts and 80 are correct
Precision|80 correct alerts / 100 alerts = 80%. Investigators spend time on 20 false alarms.
Recall|80 detected / 200 actual = 40%. The model misses 120 stockouts. The F1 score is the harmonic mean, about 53.3%.
Accuracy|9,780 true negatives plus 80 true positives give 98.6%. Predicting no stockouts at all would already score 98%.
Lowering the threshold can catch more stockouts. Check how many extra alerts the team can handle.
The remaining 9,800 orders have no stockout. Subtract the 20 false positives to obtain 9,780 true negatives. F1 = 2PR / (P + R). Try class weights or resampling on training folds only. In RAG, precision measures relevant results among those returned, and recall measures relevant results found among all relevant passages.
#
02.09 02.15|What does a forecast error cost?|Actual sales are 100 and 120 cases. Predictions are 98 and 110, so absolute errors are 2 and 10
MAE|Mean absolute error is (2 + 10) / 2 = 6 cases. A planner can read this directly in inventory units.
RMSE|Root mean squared error is √((4 + 100) / 2) ≈ 7.21 cases. Squaring gives the larger miss more influence.
R²|The mean forecast of 110 has squared errors totaling 200. The model totals 104. R² = 1 − 104 / 200 = 0.48.
If shortages cost more than excess inventory, also measure the cost of underforecasting separately.
A negative R² is possible when the model performs worse than the mean baseline. Neither MAE nor RMSE distinguishes positive from negative errors. Review signed errors by region for systematic bias.
#
02.16 02.19 02.20 02.21|What changes after a model goes live?|A replenishment system needs a fallback when inputs or customer behavior change
Anomalies|One store reports zero sales across every product. Verify the data feed and store opening status before changing its order.
Drift|A promotion shifts the sales mix across a region. Compare input distributions now and check forecast errors once actual sales arrive.
System design|Record the model version, input time and prediction. If stock data goes stale, use a tested fallback and alert a planner.
A monitoring alert starts an investigation. Confirm the cause before retraining.
Input drift changes what the model sees. Concept drift changes the relationship between inputs and outcomes. A sudden gap between offline and live results may instead mean the production system computes a feature differently. Phase 17 extends these checks to deployed applications.`,
`03.01 03.02|What does a neuron calculate?|Each neuron combines inputs using learned weights and a bias
Weighted sum|For inputs [10, 20], weights [0.5, 0.2] and bias 2, the score is 10 × 0.5 + 20 × 0.2 + 2 = 11.
Perceptron|A threshold turns a score into a yes-or-no decision. A single linear boundary can separate only some patterns.
Hidden layers|One hidden unit can respond to a deep discount. Another can respond to a weekend. A later layer can combine those signals.
A multilayer network needs nonlinear activations. Stacked linear transformations alone collapse into one.
The input layer receives features. Each row of a weight matrix computes a different score. A bias shifts its baseline. The output layer can predict cases or a probability depending on the task. Weights in hidden layers rarely have a single business interpretation.
#
03.04 03.05|The output layer should match the question|Use an activation to transform a score and a loss to measure the prediction error
Hidden units|ReLU keeps positive inputs and sets negative ones to zero. Tanh maps values between −1 and 1. GELU smoothly scales inputs in many transformers.
Quantity|A linear output can predict sales. Predicting 90 cases when 100 sell gives squared error 100. Mean squared error averages across examples.
Yes or no|Sigmoid maps a score to a probability. Binary cross-entropy penalizes confident errors on stockout labels.
One category|Softmax turns scores into probabilities that sum to one. Use categorical cross-entropy for one ticket class or one next token.
For several independent ticket tags, use one sigmoid per tag so more than one can apply.
A plain linear output can predict negative sales. Check that predictions fit the business constraints. Softmax makes sense for mutually exclusive options. For a ticket that can be both urgent and damaged, independent labels are more natural.
#
03.03 03.10 01.05|How backpropagation assigns responsibility|A tiny network predicts revenue from a learned demand estimate
Forward pass|Input x = 2, weight w = 3 and price $4 give demand h = wx = 6 and revenue y = 4h = $24. Actual revenue is $28.
Loss|L = (y − 28)² = 16. The loss changes with revenue at a rate of 2(y − 28) = −8.
Backward pass|The chain rule gives dL/dw = (−8) × 4 × 2 = −64. The optimizer can reduce this loss by increasing w a little.
Backpropagation computes the gradients. The optimizer uses them to update the weights.
A minimal autodiff framework stores each operation and its local derivative. Traverse the operations in reverse, accumulating contributions from every path. At learning rate 0.001, w becomes 3.064 and the next revenue estimate is $24.512.
#
03.06 03.09|How many times does the model update?|A retailer trains on 1,000 orders in batches of 100
Epoch and batch|One epoch covers every order once. With one update per batch, that makes 10 updates per epoch and 50 over five epochs.
SGD|Stochastic gradient descent estimates a gradient from a batch. The learning rate controls the size of the move.
Adam|Adam tracks moving averages of gradients and squared gradients. It scales the update for each parameter using that history.
A learning rate schedule can start with small steps, increase them during warmup and reduce them near the end.
A large batch can use more memory. A small batch gives noisier gradient estimates. Compare runs at the same number of updates and record the schedule. If the loss jumps repeatedly, first check the data and step size.
#
03.07 03.08 03.13|Why training stalls or memorizes examples|Track training loss, validation loss and gradient sizes to narrow the cause
Weak gradients|Tiny gradients leave early layers nearly unchanged. Choose an initialization that keeps signals at a useful scale, such as He initialization for ReLU.
Exploding gradients|Huge updates can produce invalid numbers. Check input scales, reduce the learning rate and consider clipping the gradient norm.
Overfitting|If training improves while validation gets worse, try dropout, weight decay or stopping earlier. Dropout randomly switches off activations in training.
Before a long run, check whether the network can fit a handful of correctly labeled orders.
Weight decay discourages large weights. Early stopping keeps the checkpoint with the best validation result. Switch to evaluation mode before scoring so dropout stops introducing randomness. If a tiny sample cannot be fit, check labels, shapes and gradient updates.
#
03.10 03.11 03.12|One gradient, three ways to check it|Use the same tiny example before trusting a framework on thousands of orders
By hand|For L(w) = (2w − 10)² at w = 3, expect a loss of 16 and a derivative of −16. This gives you a known result for your test.
PyTorch|Create a floating-point tensor with requires_grad=True. Compute the loss, call loss.backward() and inspect w.grad.
JAX|Write loss as a function of w. Evaluate jax.grad(loss)(3.0) to get the derivative at the same weight.
If the results differ, check the units, shapes and loss reduction before changing the optimizer.
A minimal framework helps explain gradient accumulation. In PyTorch, clear gradients between independent updates. A finite difference provides another check. Compare losses at 3 + h and 3 − h and divide the difference by 2h for a small h.
#
07.02 11.04 11.06 03.04|Where the dot product appears again|A refund assistant uses similar math at two different stages
Retrieval|The search system compares a question vector with stored passage vectors. It selects a few permitted passages for the prompt.
Self-attention|Inside a transformer, each token’s query scores available token keys. Divide the dot products by the square root of the key dimension before softmax.
Weighted sum|Attention uses these weights to combine value vectors. In “return within seven days,” the representation of “days” can pick up information from “seven.”
Retrieval selects external evidence. Attention combines information among tokens already in context.
The model learns the projections that produce queries, keys and values. A causal mask prevents access to future tokens during next-token prediction. Strong attention to one token does not prove that an answer is faithful to a source.
#
11.06 11.10 02.09 02.20|A test plan for a policy assistant|Suppose a returns team wants to know whether a new search method is worth adopting
Build a test set|Collect questions about damaged goods, ordinary returns and cases with no policy answer. Record the expected passage and required conditions.
Check retrieval|For 20 answerable questions with one target passage each, the top three results include the target 16 times. Hit rate at three is 80%.
Check generation|Only 12 of the 16 successful searches yield complete answers. Inspect the four incomplete answers and the four missed passages separately.
Correct answers on 12 of 20 questions give 60% end-to-end success. Test unsupported questions separately.
A retrieval fix could address missing evidence. A prompt or citation check could address missing conditions despite good retrieval. Compare against the same held-out cases after each change. Record source versions, latency and cost to detect regressions.`
];
const quiz = `Mathematics
01|A store sells [10, 20] units at prices [5, 3]. Calculate revenue.|10 × 5 + 20 × 3 = 110 currency units. Match each quantity to its own price.
02|Which matches [3, 4] by cosine more closely, [6, 8] or [4, 3]? Why?|[6, 8] is twice the original vector. Its cosine is 1. The other vector scores 24 / 25 = 0.96.
03|For L = (2w − 10)² at w = 3, find the gradient and the next w at rate 0.1.|The gradient is 4(2w − 10) = −16. The next weight is 3 − 0.1 × (−16) = 4.6.
04|Of 80 late orders, 20 lead to stockouts. Estimate the risk given a delay.|20 / 80 = 25%. The denominator includes only late orders because delay is the condition.
05|PCA keeps 95% of variance. What would you check before deploying it?|Test stockout recall on held-out data. A small amount of discarded variance may contain an important signal.
#
Machine learning
06|Which task predicts cases sold? Which groups stores without labels?|Use regression for quantities and clustering for groups. K-means is one clustering method.
07|A forecast uses tomorrow’s realized sales. What is wrong? How would you fix it?|Future data leaks the outcome. Use a lagged sales feature and test on a later time period.
08|A model scores 99% in training and 65% in validation. What would you investigate?|Check for overfitting and a shift in the data. Compare a simpler model using the same split.
09|Of 50 alerts, 40 are correct. There are 100 actual incidents. Find precision and recall.|Precision is 40 / 50 = 80%. Recall is 40 / 100 = 40%. The model misses 60 incidents.
10|Two absolute errors are 2 and 10 cases. Find MAE. Why is RMSE larger?|MAE is 6 cases. RMSE is √52, about 7.21 cases, because squaring gives more weight to the larger miss.
#
Deep learning
11|Inputs are [10, 20], weights [0.5, 0.2] and bias 2. Find the neuron’s score.|10 × 0.5 + 20 × 0.2 + 2 = 11. ReLU would leave this positive score unchanged.
12|A ticket can have several tags. Should its output use softmax or separate sigmoids?|Use one sigmoid per tag. Several tags may be true at once, so the probabilities need not sum to one.
13|What does backpropagation compute? Which step changes the weights?|Backpropagation computes gradients of loss. The optimizer applies an update using those gradients.
14|A model trains on 1,000 orders in batches of 100. How many updates in five epochs?|There are 10 batches per epoch and 50 updates in total if each batch triggers one update.
15|The right policy was retrieved, but the answer omitted a condition. What would you test?|Check whether the prompt contains the condition. Then score answer completeness and citation support separately from retrieval.`;
// Run with Node 22+ inside the presentation authoring runtime.
// Set ARTIFACT_MODULE to artifact_tool.mjs and SLIDE_HELPERS to the directory
// containing native_layout_slots.mjs and artifact_tool_utils.mjs.
// Set RUNTIME_PYTHON to the validation runtime. No network access is needed.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
const home=path.dirname(fileURLToPath(import.meta.url));
const work=path.join(home,'.course-build'),tmp=path.join(work,'temp'),out=path.join(work,'output');
for(const folder of [tmp,out])await fs.mkdir(folder,{recursive:true});
const {ARTIFACT_MODULE,SLIDE_HELPERS,RUNTIME_PYTHON}=process.env;
process.env.RUNTIME_NODE_MODULES ??= path.resolve(path.dirname(ARTIFACT_MODULE),'../../..');
const load=filename=>import(pathToFileURL(filename).href);
const {Presentation,PresentationFile,FileBlob}=await load(ARTIFACT_MODULE);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await load(path.join(SLIDE_HELPERS,'native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs,finalizePresentation,resolvePresentationFont}=await load(path.join(SLIDE_HELPERS,'artifact_tool_utils.mjs'));
const font=await resolvePresentationFont({availableFonts:['Arial']});
const fontPolicy={basis:'design',families:[font]};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const ink='#102D42',teal='#006B62',muted='#436072',paper='#FAFAF6',mint='#8FF2C9';
const box=(left,top,width,height)=>({left,top,width,height});
const fmt=(pt,color,bold=false)=>({typeface:font,fontSize:pt+'pt',color,bold,wrap:'square',autoFit:'none',verticalAlignment:'top',insets:0});
const text=(s,name,value,pos,style)=>{
 const t=s.shapes.add({name,geometry:'textbox',position:pos,fill:'none',line:{fill:'none',width:0,style:'solid'}});
 t.text=value;t.text.style=style;return t;
};
const master=p.masters.add('Course'),darkMaster=p.masters.add('Worked examples');
for(const m of [master,darkMaster])addSlideNumber(m,{position:box(1170,661,52,30),style:{...fmt(12,m===master?muted:mint),alignment:'right'}});
function layout(name,m,dark){
 const l=p.layouts.add(name);l.setParentLayoutId(m.id);
 const slot=(name,type,index,position,style)=>defineLayoutSlot(l,{name,type,index,position,style});
 return {l,dark,tag:slot('Section','body',2,box(62,32,1140,30),fmt(13,dark?mint:teal,true)),
 title:slot('Title','title',0,box(60,76,1170,64),fmt(32,dark?'#FFFFFF':ink,true)),
 sub:slot('Subtitle','subtitle',1,box(62,149,1150,72),fmt(18,dark?'#D4E9EE':muted))};
}
const plain=layout('Study notes',master,false),worked=layout('Worked example',darkMaster,true);
function page(tag,title,sub,dark=false){
 if(/[.]$/.test(title)||/[.]$/.test(sub))throw Error(title);
 const l=dark?worked:plain,s=p.slides.add({layoutId:l.l.id});s.background.fill=dark?ink:paper;
 for(const [slot,value] of [[l.tag,tag],[l.title,title],[l.sub,sub]])fillLayoutSlot(s,slot,value);
 return s;
}
const base='https://github.com/rohitg00/ai-engineering-from-scratch/tree/33726353c8f555baa3bc2800ae3e5a920983af5a/phases/';
const lessons=new Map();
for(const d of await fs.readdir(path.join(home,'../phases'))){
 if(!/^\d\d-/.test(d))continue;
 for(const name of await fs.readdir(path.join(home,'../phases',d)))if(/^\d\d-/.test(name))
 lessons.set(d.slice(0,2)+'.'+name.slice(0,2),d+'/'+name);
}
const used=new Set();
function notes(s,cue,refs){
 const sources=refs?refs.split(' ').map(key=>{if(!lessons.has(key))throw Error(key);used.add(key);return base+lessons.get(key)+'/docs/en.md'}):[base];
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[cue],sources});
}
function rows(s,items,dark=false,quiz=false){
 const h=quiz?85:items.length===3?113:88,w=quiz?80:287;
 items.forEach(([label,value],i)=>{
 const y=(quiz?216:229)+i*h;
 text(s,'Topic '+i,label,box(62,y,w-16,h-4),fmt(quiz?18:18,dark?mint:teal,true));
 text(s,'Explanation '+i,value,box(62+w,y,1154-w,h-4),fmt(quiz?17:17,dark?'#FFFFFF':ink));
 });
}
function takeaway(s,v,dark){text(s,'Application',v,box(62,601,1080,100),fmt(18,dark?mint:teal,true))}
const cover=p.slides.add();cover.background.fill=ink;
text(cover,'Section','AI ENGINEERING FROM SCRATCH     /     PHASES 01–03',box(67,65,1150,44),fmt(15,mint,true));
text(cover,'Title','AI foundations for retail',box(60,198,1190,126),fmt(56,'#FFFFFF',true));
text(cover,'Subtitle','A crash course in mathematics, machine learning\nand neural networks',box(66,349,1140,130),fmt(28,'#D9ECEF'));
text(cover,'Study focus','Worked examples in demand forecasting and document search',box(67,601,1150,64),fmt(18,mint));
notes(cover,'Start with a store that sells drinks and snacks. How would you compare its product mix with another store, predict demand and find the correct returns policy? All examples use illustrative data.');
const agenda=page('Study guide','How to use this course','Read one phase at a time. Open the speaker notes for worked details and links to the lessons');
rows(agenda,[['03–13   Mathematics','Represent sales as vectors, rank policy passages and calculate a model’s first weight update.'],['14–23   Machine learning','Select a model for the business question and evaluate it on orders it has never seen.'],['24–31   Deep learning','Trace a prediction through a network and explain how attention uses the dot product.'],['32–37   Practice','Answer the 15 questions on slides 32–34. Compare your reasoning with the solutions on slides 35–37.']]);
takeaway(agenda,'All examples use fictional data. Each test question is worth two points.',false);
notes(agenda,'For a short route, start with slides 5–7 on similarity and retrieval, slide 21 on classification metrics and slides 30–31 on attention and evaluation.');
const phases=['Mathematics','Machine learning','Deep learning'];
for(const [i,section] of content.entries()){
 for(const item of section.split('\n#\n')){
 const [header,...lines]=item.split('\n'),[refs,title,sub]=header.split('|');
 const cue=lines.pop(),key=lines.pop();
 const dark=['01.01 01.14','11.04 11.05','01.04','02.09 02.17','03.03','07.02','11.06 11.10'].some(v=>refs.startsWith(v));
 const s=page('Phase 0'+(i+1)+'    /    '+phases[i],title,sub,dark);
 rows(s,lines.map(v=>v.split('|')),dark);
 takeaway(s,key,dark);notes(s,cue,refs);
 }}
const missed=[...lessons.keys()].filter(x=>/^0[123]\./.test(x)&&!used.has(x));if(missed.length)throw Error(missed.join());
for(const answers of [false,true])for(const [i,block] of quiz.split('\n#\n').entries()){
 const [name,...lines]=block.split('\n');
 const s=page(answers?'Answer key':'Practice test',name+(answers?' solutions':' test'),answers?'Award one point for the result and one for the reasoning. Each section is worth ten points':'Show your reasoning. Write down all five answers before checking the solutions',!answers);
 rows(s,lines.map(line=>{const [num,q,a]=line.split('|');return [num,answers?a:q]}),!answers,true);
 notes(s,answers?'Rework any missed calculation with a fresh set of numbers. Aim for at least eight points in this section.':'Allow about seven minutes. Explain each choice in business terms.', ['01.02 01.14 01.08 01.07 01.10','02.01 02.13 02.10 02.09','03.01 03.04 03.03 03.06 11.06'][i]);
}
const candidatePath=path.join(tmp,'candidate.pptx'),finalPath=path.join(out,'Foundations-'+Date.now()+'.pptx');
await (await PresentationFile.exportPptx(p)).save(candidatePath);
const validator=n=>path.join(SLIDE_HELPERS,'inspect_presentation_'+n+'.py');
await finalizePresentation({workspaceDir:work,candidatePath,finalPath,pythonExecutable:RUNTIME_PYTHON,integrityValidatorPath:validator('package_integrity'),layoutValidatorPath:validator('layout_geometry'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry'],fontPolicy,verifyArtifactToolImport:true,receiptPath:path.join(tmp,'check.json')});
console.log('Validated',finalPath);
const saved=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(const [i,slide] of saved.slides.items.entries()){
 const image=await saved.export({slide,format:'png',scale:1});
 await fs.writeFile(path.join(tmp,(i+1)+'.png'),new Uint8Array(await image.arrayBuffer()));
}
console.log('Rendered',saved.slides.items.length);

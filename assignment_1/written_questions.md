## Written Question 1: Practicing Analytic Tools

### 1.1 

The value of a state is just the average of action-values, weighted by how likely the policy is to take each action:

$$
v^\pi(s) = \sum_a \pi(a|s) \cdot q^\pi(s,a)
$$

### 1.2 

Definition of conditional expectation:

$$
\bar R(s,a,\bar s) = \sum_{r} r \cdot \Pr\!\left(R_{t+1}=r \mid S_t=s, A_t=a, S_{t+1}=\bar s\right).
$$


Bayes’ rule:

$$
\Pr\!\left(R_{t+1}=r \mid s,a,\bar s\right)
= \frac{\Pr\!\left(R_{t+1}=r,\, S_{t+1}=\bar s \mid s,a\right)}
       {\Pr\!\left(S_{t+1}=\bar s \mid s,a\right)}
= \frac{p(r,\bar s \mid s,a)}{p(\bar s \mid s,a)}.
$$


marginalize the joint over rewards:

$$
p(\bar s \mid s,a) = \sum_{r'} p(r',\bar s \mid s,a).
$$


substitute back:

$$
\bar R(s,a,\bar s) = \sum_r r \cdot 
\frac{p(r,\bar s \mid s,a)}
     {\sum_{r'} p(r',\bar s \mid s,a)}.
$$


Why no $\pi$?

Once we condition on $(s,a,\bar s)$, the reward distribution is completely determined by the environment model $p(r,\bar s \mid s,a)$.  
It does not depend on the policy, since the policy only decides which action to take, not how the environment generates rewards after that.


### 1.3

Given:
$$\bar q^\pi(s,a,\bar s)=\mathbb E_\pi\left[G_t\mid S_t=s,A_t=a,S_{t+1}=\bar s\right]$$
Transition–reward model $p(r,\bar s\mid s,a)$ 
its transition marginal $p(\bar s\mid s,a)=\sum_{r'}p(r',\bar s\mid s,a)$.


Law of total expectation over the next state:

$$
\begin{aligned}
q^\pi(s,a)
&=\mathbb E_\pi\left[G_t\mid S_t=s,A_t=a\right] \\
&=\sum_{\bar s}\mathbb E_\pi\left[G_t\mid s,a,\bar s\right]\Pr(\bar s\mid s,a) \\
&=\sum_{\bar s}\bar q^\pi(s,a,\bar s) \cdot p(\bar s\mid s,a)
\end{aligned}
$$
So
$$
q^\pi(s,a)=\sum_{\bar s} p(\bar s\mid s,a) \cdot \bar q^\pi(s,a,\bar s)
$$


Why index by $\pi$?

We index by $\pi$ because after reaching the next state $S_{t+1}=\bar s$, the future rewards depend on which actions the policy $\pi$ will choose. One-step terms like $p(\bar s|s,a)$ or $\bar R(s,a,\bar s)$ come only from the environment and do not depend on the policy.


## Written Question 2: Deterministic Frozen Lake

### 2.1

* States:
  Each cell on the $8 \times 8$ board is a state.
  So the state space is all 64 grid positions $S=\{0,1,\dots,63\}$.

* Actions: 
  * Four possible moves from each state:
    Left, Right, Up, Down (A={0,1,2,3}).

* Rewards:
  * (+1) if the agent reaches the goal (treasure).
  * (-1) if the agent falls into a hole (lake).
  * (0) otherwise (just moving on frozen tiles without finishing).

### 2.2

Terminal states:
The goal cell (treasure): reaching it ends the game.
Any hole cell (lake): falling in ends the game.

### 2.3

A policy is a probability distribution over actions at each state:
$$
\pi(a|s), \quad a \in \{0,1,2,3\}, \; s \in \{0,\dots,63\}
$$
So for each state, we need to store 4 probabilities.

Each probability is stored with 16 bits. So per state:
$$
4 \times 16 = 64 \text{ bits}
$$

There are 64 states ($8 \times 8$ board). So total:
$$
64 \times 64 = 4096 \text{ bits}
$$

### 2.4

With zero slip, an optimal deterministic policy is to follow any shortest safe path from the start `S` to the goal `G` that never steps on a hole. So one optimal path is **from `S`, move right to the last column, then move down to `G`**, which avoids all holes and has the minimum manhattan distance, so it’s optimal under the usual rewards (goal +1, hole −1, otherwise 0).

### 2.5

The 2.4 policy reaches the goal from the start state with certainty, never enters a hole, and does so in the shortest number of steps. This means the value under this policy is greater than or equal to the value under any other policy. Therefore, by definition ($v^{\pi^*}(s) \ge v^\pi(s)$ for all $\pi$), it is an optimal policy.

### 2.6

No, the optimal policy is not unique. For instance, besides going right then down (the 2.4 policy), another policy that goes down first then right to reach the goal is also optimal. Both guarantee reaching the goal with maximum value.

### 2.7

Because the environment is deterministic (no slip), you can loop forever between safe non-terminal tiles. For example: From the start `S` at $(0,0)$, always move right to $(0,1)$, then from $(0,1)$ always move left back to $(0,0)$; repeat forever.

### 2.8

We can add a step counter.
For example, define the state as a pair $(s, t)$ where $s$ is the board position and $t$ is the number of steps taken so far.

Then set a maximum step limit (like Gymnasium does). Once $t$ reaches this limit, the state becomes terminal regardless of the board position.

This way, looping forever is impossible. Every episode ends either by reaching the goal, falling into a hole, or hitting the step limit.

### 2.9

Keep the standard rewards ($+1$ for goal, $-1$ for hole, $0$ otherwise), but add a penalty for revisiting squares. For example: Give a small negative reward (like $-0.1$) whenever the agent steps on a square it has already visited in the same episode.

This encourages the agent to seek the goal efficiently without looping or retracing, since repeated visits lower the total return.

## Written Question 3: Cart Pole

### 3.1

* States:
  * Cart position $x$
  * Cart velocity $\dot{x}$
  * Pole angle $\theta$
  * Pole angular velocity $\dot{\theta}$

* Actions:
  * Push cart to the left
  * Push cart to the right

* Rewards:
  $+1$ for every time step the pole remains upright and the cart stays within bounds;
  episode ends with $0$ if the pole falls too far or the cart moves out of bounds.


### 3.2

Yes. In an idealized physical setup (friction fixed, $0$ noise, exact system parameters known), the dynamics of the cart and pole follow deterministic Newtonian motion, which means the transition function $p(s' \mid s,a)$ can be written exactly from physics.

## Written Question 4: Cliff Walking

### 4.1

* States:
    Cells on a $4 \times 12$ grid.

* Actions:
    Up, Down, Left, Right.

* Rewards:
  * $-1$ for each step on normal tiles,
  * $-100$ if you step into the cliff (and the episode resets to start),
  * $0$ upon reaching the goal.

### 4.2

Transition function $p(s'|s,a)$:

$$
p(s'|s,a) =
\begin{cases}
1 & \text{if $s'$ is the valid next cell from $s$ by action $a$ (normal move)} \\[6pt]
1 & \text{if $s'=\text{start}$ and action $a$ moves into the cliff} \\[6pt]
1 & \text{if $s'=\text{goal}$ and action $a$ moves into the goal} \\[6pt]
0 & \text{otherwise.}
\end{cases}
$$

Reward function $R(s,a,s')$:

$$
R(s,a,s') =
\begin{cases}
-100 & \text{if $s'$ is a cliff cell} \\
-1 & \text{otherwise}
\end{cases}
$$

### 4.3

Yes. The goal cell is terminal. 
Stepping into any cliff cell also terminates the episode.

### 4.4

The optimal policy is to follow the safe path along the top edge of the grid from the start to the goal, avoiding the cliff.

### 4.5

No. A random policy has a chance of stepping into the cliff, which causes a large penalty (−100), which lowers the expected return compared to the safe deterministic path. Therefore, no random policy can be optimal.
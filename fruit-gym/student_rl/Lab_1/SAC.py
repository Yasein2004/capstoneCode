"""
SAC -- Soft Actor-Critic (Haarnoja, Zhou, Abbeel & Levine, 2018; automatic
temperature tuning from Haarnoja et al., 2019).

The three equations that actually matter for a review:

  1. Objective: maximize E[ sum_t r_t + alpha * H(pi(.|s_t)) ]
     -- reward the policy for staying spread out, not just for scoring well.

  2. Soft Bellman backup (critic target):
        y = r + gamma * ( min(Q1',Q2')(s',a') - alpha * log pi(a'|s') ),  a' ~ pi(.|s')
     -- an ordinary TD target with the *entropy* of the next state's action
     distribution folded into the "value" of that state, not just its reward.

  3. Policy improvement (actor loss):
        maximize E[ min(Q1,Q2)(s,a) - alpha * log pi(a|s) ],  a ~ pi(.|s)
     -- pick high-value actions while staying spread out; a ~ pi(.|s) is drawn
     with the reparameterization trick, so this is gradient ascent through a
     differentiable sampling step, not a score-function estimator.

Alpha is learned automatically rather than fixed: gradient descent on
    loss(alpha) = -alpha * (log pi(a|s) + target_entropy).detach()
which pushes alpha up when the policy's entropy is below target_entropy
(usually -action_dim) and down when it's above -- so alpha settles wherever
entropy matches the target, instead of needing to be hand-tuned per task.
"""
import numpy as np
import torch
import torch.nn.functional as F 

from common import GaussianActor, DoubleQCritic, soft_update


class SACAgent:
    def __init__(self, state_dim, action_dim, device='cpu', hidden_dim=256,
                 lr=3e-4, gamma=0.99, tau=0.005):
        self.device = device
        self.gamma = gamma
        self.tau = tau

        self.actor = GaussianActor(state_dim, action_dim, hidden_dim).to(device)
        self.critic = DoubleQCritic(state_dim, action_dim, hidden_dim).to(device)
        self.critic_target = DoubleQCritic(state_dim, action_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.log_alpha = torch.tensor(np.log(0.1), device=device, requires_grad=True)
        self.target_entropy = -float(action_dim)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, state, eval_mode=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        sample, _, mean = self.actor(state)
        action = mean if eval_mode else sample
        return action.cpu().numpy()[0]

    def update(self, batch):
        obs, action, reward, next_obs, discount = batch

        # --- critic: soft Bellman backup (equation 2) ---
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, next_action)
            target_v = torch.min(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target_q = reward + discount * target_v
        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # --- actor: policy improvement (equation 3), reparameterized ---
        new_action, log_prob, _ = self.actor(obs)
        q1_new, q2_new = self.critic(obs, new_action)
        actor_loss = (self.alpha.detach() * log_prob - torch.min(q1_new, q2_new)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # --- temperature: automatic entropy tuning ---
        alpha_loss = -(self.alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        soft_update(self.critic_target, self.critic, self.tau)
        return {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item(),
                'alpha': self.alpha.item()}

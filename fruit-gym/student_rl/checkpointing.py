import os
import torch

def save_checkpoint(filepath, step, episode, agent):
    ckpt = {
        'step': step,
        'episode': episode,
        'encoder': agent.encoder.state_dict(),
        'actor': agent.actor.state_dict(),
        'critic': agent.critic.state_dict(),
        'critic_target': agent.critic_target.state_dict(),
        'value_predictor': agent.value_predictor.state_dict(),
        'encoder_opt': agent.encoder_opt.state_dict(),
        'actor_opt': agent.actor_opt.state_dict(),
        'critic_opt': agent.critic_opt.state_dict(),
        'predictor_opt': agent.predictor_opt.state_dict(),
        'awaken_step': agent.awaken_step,
        'dormant_ratio': agent.dormant_ratio,
    }
    tmp = filepath + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, filepath)   # a crash mid-write can't corrupt the last good checkpoint


def load_checkpoint(filepath, agent, device):
    ckpt = torch.load(filepath, map_location=device)
    agent.encoder.load_state_dict(ckpt['encoder'])
    agent.actor.load_state_dict(ckpt['actor'])
    agent.critic.load_state_dict(ckpt['critic'])
    agent.critic_target.load_state_dict(ckpt['critic_target'])
    agent.value_predictor.load_state_dict(ckpt['value_predictor'])
    agent.encoder_opt.load_state_dict(ckpt['encoder_opt'])
    agent.actor_opt.load_state_dict(ckpt['actor_opt'])
    agent.critic_opt.load_state_dict(ckpt['critic_opt'])
    agent.predictor_opt.load_state_dict(ckpt['predictor_opt'])
    agent.awaken_step = ckpt['awaken_step']
    agent.dormant_ratio = ckpt['dormant_ratio']
    return ckpt['step'], ckpt['episode']
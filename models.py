import torch
import torch.nn as nn


class GRUD(nn.Module):

    def __init__(self, input_dim, h_dim, output_dim):
        super().__init__()

        self.h_dim = h_dim

        gate_input_dim = input_dim + h_dim + input_dim

        self.update_gate = nn.Sequential(
            nn.Linear(gate_input_dim, h_dim),
            nn.Sigmoid()
        )
        self.reset_gate = nn.Sequential(
            nn.Linear(gate_input_dim, h_dim),
            nn.Sigmoid() 
        )
        self.new_h = nn.Sequential(
            nn.Linear(gate_input_dim, h_dim),
            nn.Tanh() 
        )

        # Input decay (diagonal matrix)
        self.gamma_x_weight = nn.Parameter(torch.full((input_dim,), 0.01))
        self.gamma_x_bias = nn.Parameter(torch.full((input_dim,), 0.01))

        # Hidden state decay
        self.gamma_h = nn.Linear(input_dim, h_dim)

        self.output_proj = nn.Linear(h_dim, output_dim)


    def forward(self, x, m, delta, x_mean, lengths):
        B, T, C = x.shape

        h = torch.zeros(B, self.h_dim, device=x.device)
        x_prev = x_mean.unsqueeze(0).expand(B, -1)

        for t in range(T):
            h_last = h

            x_t = x[:, t, :]
            m_t = m[:, t, :]
            delta_t = delta[:, t, :]

            gamma_x = torch.exp(-torch.relu(self.gamma_x_weight * delta_t + self.gamma_x_bias))
            gamma_h = torch.exp(-torch.relu(self.gamma_h(delta_t)))

            x_imputed = gamma_x * x_prev + (1-gamma_x) * x_mean
            x_t = torch.where(m_t.bool(), x_t, x_imputed)

            h = gamma_h * h

            x_prev = torch.where(m_t.bool(), x_t, x_prev)

            z = self.update_gate(torch.concat((x_t, h, m_t), dim=-1))
            r = self.reset_gate(torch.concat((x_t, h, m_t), dim=-1))
            h_new = self.new_h(torch.concat((x_t, r*h, m_t), dim=-1))

            h = (1-z) * h + z * h_new

            valid = (t < lengths).unsqueeze(1)
            h = torch.where(valid, h, h_last) # freeze h after the end

        out = self.output_proj(h)

        return out

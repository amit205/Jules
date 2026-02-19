import torch
import torch.nn as nn
import torch.nn.functional as F

class APLoss(nn.Module):
    """
    Simplified Differentiable Average Precision Loss proxy.
    Ideally, use a specialized implementation like `fast_ap` or the specific AP Loss formulation from R2D2 paper.
    Here we use a reliability-weighted Triplet Margin Loss as a proxy for demonstration.
    """
    def __init__(self, margin=1.0):
        super(APLoss, self).__init__()
        self.margin = margin

    def forward(self, descriptors, reliability=None):
        """
        descriptors: (N, D) where N is even, and i, i+1 are pairs.
        reliability: (N, 1) or None.
        """
        N = descriptors.size(0)
        assert N % 2 == 0, "Batch size must be even (pairs)"
        bs = N // 2

        # Split into anchor and positive
        anchor = descriptors[0::2]
        positive = descriptors[1::2]

        if reliability is not None:
            r_anchor = reliability[0::2]
            r_pos = reliability[1::2]
            # Reliability of the pair is the geometric mean (or min) of individual reliabilities
            r = (r_anchor * r_pos + 1e-8).sqrt()
        else:
            r = torch.ones(bs, 1, device=descriptors.device)

        # Positive distance (squared Euclidean)
        pos_dist = (anchor - positive).pow(2).sum(1, keepdim=True)

        # Negative mining: for each anchor, pick a hard negative
        # Or simply use random negatives for simplicity
        # anchor: (B, D)
        # positive: (B, D)

        # Distance matrix (B, B)
        dist_mat = torch.cdist(anchor, positive, p=2).pow(2)
        # Diagonal is positive distance
        # Off-diagonal are negative distances

        # Mask diagonal
        eye = torch.eye(bs, device=descriptors.device).bool()
        pos_dists = dist_mat[eye].view(bs, 1)
        neg_dists = dist_mat[~eye].view(bs, bs-1)

        # Hardest negative for each anchor
        hardest_neg_dist, _ = neg_dists.min(dim=1, keepdim=True)

        # Triplet Margin Loss: max(0, pos - neg + margin)
        loss = F.relu(pos_dists - hardest_neg_dist + self.margin)

        # Weighted by reliability
        # Typically we want to maximize AP. Here we minimize loss.
        # High reliability should correspond to easy pairs (low loss)?
        # Actually, R2D2 learns R to predict AP.
        # So we want to maximize AP_w(D, R).

        # In this proxy:
        # Minimize (loss * R) + (1 - R) ? No.
        # If R is high, we care about the loss. If R is low, we don't care.
        # But we also want R to be high on average (or high where possible).
        # Simply: loss = (loss * r).mean() - lambda * r.mean()
        # This encourages R to be 1 everywhere to minimize the second term,
        # but minimizing the first term pushes R to 0 where loss is high.
        # So R learns to be low where loss is high (hard/impossible pairs) and high where loss is low.

        weighted_loss = (loss * r).mean()
        regularization = 1.0 - r.mean() # Encourage high reliability generally

        return weighted_loss + 0.1 * regularization

class R2D2Loss(nn.Module):
    def __init__(self):
        super(R2D2Loss, self).__init__()
        self.desc_loss = APLoss()

    def forward(self, output1, output2, correspondence_mask=None):
        """
        output1, output2: dicts containing 'descriptors', 'reliability', 'repeatability'
        correspondence_mask: Boolean mask or indices indicating valid correspondences.

        For simplicity, assume output1 and output2 are aligned patches or keypoints
        extracted at corresponding locations.
        """
        desc1 = output1['descriptors']
        desc2 = output2['descriptors']

        rel1 = output1['reliability']
        rel2 = output2['reliability']

        rep1 = output1['repeatability']
        rep2 = output2['repeatability']

        # Interleave for APLoss
        # Inputs are (B, C, H, W)
        # We want to pair corresponding pixels (b, h, w) from image 1 and image 2.
        # Permute to (B, H, W, 2, C)
        B, C, H, W = desc1.shape
        descriptors = torch.stack([desc1, desc2], dim=1) # (B, 2, C, H, W)
        descriptors = descriptors.permute(0, 3, 4, 1, 2).reshape(-1, C) # (B*H*W*2, C)

        # Reliability (B, 1, H, W)
        reliability = torch.stack([rel1, rel2], dim=1) # (B, 2, 1, H, W)
        reliability = reliability.permute(0, 3, 4, 1, 2).reshape(-1, 1) # (B*H*W*2, 1)

        loss_desc = self.desc_loss(descriptors, reliability)

        # Repeatability Loss
        # Maximize cosine similarity between repeatability maps
        # S(U) . S(U')
        # Here we just maximize the product of repeatability scores at corresponding locations
        # and minimize it elsewhere?
        # Paper: "maximize cosine similarity between spatial heatmap responses"
        # Since inputs here are likely dense maps or aligned patches:

        # Basic proxy: Maximize correlation
        # Cosine similarity of flattened maps
        cos_sim = F.cosine_similarity(rep1.flatten(1), rep2.flatten(1), dim=1).mean()
        loss_rep = 1.0 - cos_sim

        return loss_desc + loss_rep

if __name__ == '__main__':
    loss_fn = R2D2Loss()
    # Dummy outputs (batch, dim, H, W) -> flattened or pooled for test
    B, C, H, W = 4, 128, 1, 1
    out1 = {
        'descriptors': torch.randn(B, C),
        'reliability': torch.rand(B, 1),
        'repeatability': torch.rand(B, 1, H, W)
    }
    out2 = {
        'descriptors': torch.randn(B, C),
        'reliability': torch.rand(B, 1),
        'repeatability': torch.rand(B, 1, H, W)
    }

    loss = loss_fn(out1, out2)
    print("R2D2 Loss:", loss.item())

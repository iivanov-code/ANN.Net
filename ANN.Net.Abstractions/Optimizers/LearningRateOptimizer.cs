namespace ANN.Net.Abstractions.Optimizers
{
    public abstract class LearningRateOptimizer
    {
        /// <summary>
        /// Interpolation of <see cref="LookaheadAlpha"/> when it is not set, as in the Lookahead paper
        /// </summary>
        public const float DefaultLookaheadAlpha = 0.5f;

        private float weightDecay;

        // null until Lookahead is set, so optimizers without it, one per synapse in neuron networks, keep a reference only
        private LookaheadData lookahead;

        public Rate LearningRate { get; set; }

        /// <summary>
        /// Decoupled weight decay (Loshchilov and Hutter): every step first shrinks the values by
        /// learning rate × weight decay of themselves, then applies the update of the optimizer, so the decay does not
        /// pass through the moving averages of Adam-like optimizers. 0 (the default) turns it off; with Adam this is
        /// AdamW. Applies to every value the optimizer updates, biases included. LAMB adds the decay to its step instead,
        /// so that it goes through the trust ratio, as in its paper
        /// </summary>
        public float WeightDecay
        {
            get => weightDecay;
            set
            {
                if (!(value >= 0) || float.IsInfinity(value))
                    throw new System.ArgumentOutOfRangeException(nameof(value), value, "Must be a non-negative number");

                weightDecay = value;
            }
        }

        /// <summary>
        /// Lookahead (Zhang, Lucas, Hinton and Ba, 2019) on top of the optimizer: besides the fast values the optimizer
        /// updates, it keeps a slow copy of them. After every <see cref="LookaheadSteps"/> steps the slow values move
        /// <see cref="LookaheadAlpha"/> of the way to the fast ones and the fast values start again from there. 0 (the
        /// default) turns it off; the paper suggests 5 (with an alpha of 0.5) to 10. It works with every optimizer type, and
        /// the slow values are part of the optimizer state a checkpoint saves. Plain gradient descent in layered and graph
        /// networks shares one optimizer per layer, which has no room for slow values, so it does not take Lookahead
        /// </summary>
        public int LookaheadSteps
        {
            get => lookahead?.Steps ?? 0;
            set
            {
                if (value < 0) throw new System.ArgumentOutOfRangeException(nameof(value), value, "Must not be negative");
                if (value > 0 && !CanLookAhead)
                    throw new System.NotSupportedException("This optimizer is shared by many values and cannot keep slow values for Lookahead");
                if (value == 0 && lookahead == null) return;

                (lookahead ??= new LookaheadData()).Steps = value;
            }
        }

        /// <summary>
        /// How far the slow values of <see cref="LookaheadSteps"/> move toward the fast ones at every synchronization, in
        /// (0, 1]; 0.5 by default (<see cref="DefaultLookaheadAlpha"/>). 1 makes Lookahead the optimizer alone
        /// </summary>
        public float LookaheadAlpha
        {
            get => lookahead?.Alpha ?? DefaultLookaheadAlpha;
            set
            {
                if (!(value > 0 && value <= 1)) throw new System.ArgumentOutOfRangeException(nameof(value), value, "Must be in (0, 1]");
                if (value.Equals(DefaultLookaheadAlpha) && lookahead == null) return;

                (lookahead ??= new LookaheadData()).Alpha = value;
            }
        }

        /// <summary>
        /// Whether the optimizer can keep the slow values of Lookahead; false for an optimizer shared by many values
        /// </summary>
        protected virtual bool CanLookAhead => true;

        /// <summary>
        /// For an optimizer of one value: the steps of the current Lookahead cycle taken so far (0 at its start)
        /// </summary>
        protected int LookaheadPosition
        {
            get => lookahead?.Position ?? 0;
            set
            {
                if (value < 0) throw new System.ArgumentOutOfRangeException(nameof(value), value, "Must not be negative");
                if (value == 0 && lookahead == null) return;

                (lookahead ??= new LookaheadData()).Position = value;
            }
        }

        /// <summary>
        /// For an optimizer of one value: the slow value of Lookahead, the value at the start of the current cycle
        /// </summary>
        protected Quad LookaheadSlowValue
        {
            get => lookahead?.Slow ?? 0;
            set
            {
                if (value == 0 && lookahead == null) return;

                (lookahead ??= new LookaheadData()).Slow = value;
            }
        }

        /// <summary>
        /// The slow value after a synchronization of Lookahead: slow + α (fast - slow)
        /// </summary>
        protected static Quad LookaheadInterpolation(Quad slow, Quad fast, float alpha) => slow + (alpha * (fast - slow));

        /// <summary>
        /// Lookahead (Zhang et al., 2019) for an optimizer of one value: <paramref name="updated"/> is the value its rule
        /// computed from <paramref name="previous"/>. The slow value is the value at the first step of every cycle of
        /// <see cref="LookaheadSteps"/> steps (after a synchronization both are equal, so it needs no initialization);
        /// at the last step it moves <see cref="LookaheadAlpha"/> of the way to the updated value, which becomes it
        /// </summary>
        protected Quad LookAhead(Quad previous, Quad updated)
        {
            if (lookahead == null) return updated;

            int steps = lookahead.Steps;
            if (steps == 0 || lookahead.Position >= steps)
            {
                lookahead.Position = 0;
                if (steps == 0) return updated;
            }

            if (lookahead.Position == 0) lookahead.Slow = previous;
            if (++lookahead.Position < steps) return updated;

            lookahead.Position = 0;
            lookahead.Slow = LookaheadInterpolation(lookahead.Slow, updated, lookahead.Alpha);
            return lookahead.Slow;
        }

        [System.Serializable]
        private sealed class LookaheadData
        {
            public int Steps;
            public float Alpha = DefaultLookaheadAlpha;
            public int Position;
            public Quad Slow;
        }

        /// <summary>
        /// What every value is multiplied by before a step: 1 - learning rate × weight decay
        /// </summary>
        protected Quad DecayFactor => 1 - ((float)LearningRate * weightDecay);

        /// <summary>
        /// The value shrunk by the weight decay, before the update of the optimizer is applied to it
        /// </summary>
        protected Quad Decay(Quad value) => weightDecay == 0 ? value : value * DecayFactor;
    }
}

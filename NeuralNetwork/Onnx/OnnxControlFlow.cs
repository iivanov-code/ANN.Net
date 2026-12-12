using System;
using System.Collections.Generic;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// The control-flow operators If, Loop and Scan, whose subgraphs read the values of the graphs around them
    /// </summary>
    internal sealed partial class OnnxGraphRunner
    {
        private OnnxGraphRunner Subgraph(OnnxNode node, string attribute)
        {
            if (!node.Attributes.TryGetValue(attribute, out OnnxAttribute value) || value.Graph == null)
                throw new InvalidOperationException($"{node.OpType} needs the graph attribute {attribute}");
            return this.subgraphs[value.Graph];
        }

        private static long[] IntsOf(OnnxNode node, string name) => node.Attributes.TryGetValue(name, out OnnxAttribute a) ? a.Ints.ToArray() : null;

        private OnnxTensor[] If(OnnxNode node, OnnxTensor[] inputs, OnnxScope scope)
        {
            OnnxTensor condition = inputs.Length > 0 ? inputs[0] : null;
            if (condition == null || condition.Length != 1) throw new InvalidOperationException("The condition of If must hold one value");
            OnnxGraphRunner branch = this.Subgraph(node, condition[0] != 0 ? "then_branch" : "else_branch");
            return branch.Run(Array.Empty<OnnxTensor>(), scope);
        }

        /// <summary>
        /// Loop: runs the body while the iteration is below the trip count M and the condition holds (either input may
        /// be left out), passing the loop-carried values from one iteration to the next and stacking the scan outputs
        /// </summary>
        private OnnxTensor[] Loop(OnnxNode node, OnnxTensor[] inputs, OnnxScope scope)
        {
            OnnxGraphRunner body = this.Subgraph(node, "body");
            OnnxTensor tripCount = inputs.Length > 0 ? inputs[0] : null, initialCondition = inputs.Length > 1 ? inputs[1] : null;
            OnnxTensor[] carried = inputs.Skip(2).ToArray();
            if (carried.Any(x => x == null)) throw new InvalidOperationException("Loop needs every loop-carried value");

            int states = carried.Length;
            int scans = body.graph.Outputs.Count - 1 - states;
            if (body.graph.Inputs.Count != states + 2 || scans < 0)
                throw new InvalidOperationException($"The body of Loop takes {body.graph.Inputs.Count} inputs and gives {body.graph.Outputs.Count} outputs for {states} loop-carried values");

            long maximum = tripCount == null ? long.MaxValue : (long)tripCount[0];
            bool condition = initialCondition == null || initialCondition[0] != 0;
            var scanned = Enumerable.Range(0, scans).Select(_ => new List<OnnxTensor>()).ToArray();
            for (long iteration = 0; iteration < maximum && condition; iteration++)
            {
                OnnxTensor conditionValue = OnnxTensor.Booleans();
                conditionValue[0] = condition ? 1 : 0;
                var arguments = new List<OnnxTensor>(states + 2) { new OnnxTensor(new[] { iteration }), conditionValue };
                arguments.AddRange(carried);

                OnnxTensor[] outputs = body.Run(arguments, scope);

                // the body's condition ends the loop even without a condition input, as in ONNX Runtime and the ONNX reference
                // implementation (the pseudo-code of the specification calls it ignored there)
                condition = outputs[0][0] != 0;
                carried = outputs.Skip(1).Take(states).ToArray();
                for (int k = 0; k < scans; k++) scanned[k].Add(outputs[1 + states + k]);
            }

            return carried.Concat(scanned.Select(x => Stack(x, 0, reverse: false))).ToArray();
        }

        /// <summary>
        /// Scan (opset 9 on): runs the body once per slice of the scan inputs along their scan axes, in their directions,
        /// passing the state values from one iteration to the next and stacking the scan outputs along their axes
        /// </summary>
        private OnnxTensor[] Scan(OnnxNode node, OnnxTensor[] inputs, OnnxScope scope)
        {
            if (this.graph.OpsetVersion < 9) throw new NotSupportedException("Scan of operator sets before 9, with a batch axis, is not supported");
            OnnxGraphRunner body = this.Subgraph(node, "body");
            int scanInputs = node.Attributes.TryGetValue("num_scan_inputs", out OnnxAttribute count) ? (int)count.Int : throw new InvalidOperationException("Scan needs num_scan_inputs");
            int states = inputs.Length - scanInputs;
            int scanOutputs = body.graph.Outputs.Count - states;
            if (states < 0 || scanOutputs < 0 || body.graph.Inputs.Count != inputs.Length)
                throw new InvalidOperationException($"The body of Scan takes {body.graph.Inputs.Count} inputs and gives {body.graph.Outputs.Count} outputs for {inputs.Length} inputs");

            long[] inputAxes = IntsOf(node, "scan_input_axes") ?? new long[scanInputs];
            long[] inputDirections = IntsOf(node, "scan_input_directions") ?? new long[scanInputs];
            long[] outputAxes = IntsOf(node, "scan_output_axes") ?? new long[scanOutputs];
            long[] outputDirections = IntsOf(node, "scan_output_directions") ?? new long[scanOutputs];

            var sequences = new OnnxTensor[scanInputs];
            var axes = new int[scanInputs];
            int length = -1;
            for (int j = 0; j < scanInputs; j++)
            {
                sequences[j] = inputs[states + j] ?? throw new InvalidOperationException("Scan needs every scan input");
                axes[j] = AxisOf(inputAxes[j], sequences[j].Rank);
                int size = sequences[j].Shape[axes[j]];
                if (length >= 0 && size != length) throw new InvalidOperationException($"The scan inputs of Scan have {length} and {size} slices");
                length = size;
            }

            OnnxTensor[] carried = inputs.Take(states).ToArray();
            var scanned = Enumerable.Range(0, scanOutputs).Select(_ => new List<OnnxTensor>()).ToArray();
            for (int t = 0; t < Math.Max(length, 0); t++)
            {
                var arguments = new List<OnnxTensor>(carried);
                for (int j = 0; j < scanInputs; j++) arguments.Add(SliceAt(sequences[j], axes[j], inputDirections[j] == 1 ? length - 1 - t : t));

                OnnxTensor[] outputs = body.Run(arguments, scope);
                carried = outputs.Take(states).ToArray();
                for (int k = 0; k < scanOutputs; k++) scanned[k].Add(outputs[states + k]);
            }

            var results = new List<OnnxTensor>(carried);
            for (int k = 0; k < scanOutputs; k++)
            {
                int rank = scanned[k].Count > 0 ? scanned[k][0].Rank + 1 : 1;
                results.Add(Stack(scanned[k], AxisOf(outputAxes[k], rank), outputDirections[k] == 1));
            }

            return results.ToArray();
        }

        private static int AxisOf(long axis, int rank)
        {
            long result = axis < 0 ? axis + rank : axis;
            if (result < 0 || result >= rank) throw new InvalidOperationException($"Axis {axis} is outside a tensor of rank {rank}");
            return (int)result;
        }

        /// <summary>
        /// The slice <paramref name="index"/> of <paramref name="input"/> along <paramref name="axis"/>, without that axis
        /// </summary>
        private static OnnxTensor SliceAt(OnnxTensor input, int axis, int index)
        {
            int[] shape = input.Shape.Where((_, i) => i != axis).ToArray();
            int outer = OnnxTensor.Size(input.Shape[..axis]), inner = OnnxTensor.Size(input.Shape[(axis + 1)..]), size = input.Shape[axis];
            OnnxTensor output = input.Like(shape);
            for (int o = 0; o < outer; o++)
            {
                int from = ((o * size) + index) * inner;
                if (input.IsFloat) Array.Copy(input.Data, from, output.Data, o * inner, inner);
                else Array.Copy(input.Int64Data, from, output.Int64Data, o * inner, inner);
            }

            return output;
        }

        /// <summary>
        /// The tensors of equal shapes stacked along a new axis <paramref name="axis"/>, last first when
        /// <paramref name="reverse"/>
        /// </summary>
        private static OnnxTensor Stack(List<OnnxTensor> items, int axis, bool reverse)
        {
            if (items.Count == 0) return OnnxTensor.Floats(0);

            OnnxTensor first = items[0];
            if (items.Any(x => !x.Shape.SequenceEqual(first.Shape)))
                throw new InvalidOperationException("The scan outputs of an iteration must all have the same shape");

            int count = items.Count;
            int[] shape = first.Shape[..axis].Append(count).Concat(first.Shape[axis..]).ToArray();
            int outer = OnnxTensor.Size(first.Shape[..axis]), inner = OnnxTensor.Size(first.Shape[axis..]);
            OnnxTensor output = first.Like(shape);
            for (int t = 0; t < count; t++)
            {
                OnnxTensor item = items[reverse ? count - 1 - t : t];
                for (int o = 0; o < outer; o++)
                {
                    int to = ((o * count) + t) * inner;
                    if (output.IsFloat) Array.Copy(item.ToFloats(), o * inner, output.Data, to, inner);
                    else Array.Copy(item.ToLongs(), o * inner, output.Int64Data, to, inner);
                }
            }

            return output;
        }
    }
}

using System;
using System.Linq;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Operators that run along one axis by position: CumSum, TopK, GatherElements and ScatterElements
    /// </summary>
    internal static partial class OnnxOperators
    {
        private static OnnxTensor[] RunIndexed(OnnxNode node, OnnxTensor[] inputs)
        {
            switch (node.OpType)
            {
                case "CumSum":
                    return One(CumulativeSum(inputs[0], inputs[1], Int(node, "exclusive", 0) != 0, Int(node, "reverse", 0) != 0));
                case "TopK":
                    return TopK(node, inputs[0], inputs[1]);
                case "GatherElements":
                    return One(GatherElements(inputs[0], inputs[1], Int(node, "axis", 0)));
                case "ScatterElements":
                    return One(ScatterElements(inputs[0], inputs[1], inputs[2], Int(node, "axis", 0), String(node, "reduction", "none")));
                default:
                    return null;
            }
        }

        private static void Set(OnnxTensor tensor, int index, double value)
        {
            if (tensor.IsFloat) tensor.Data[index] = (float)value;
            else tensor.Int64Data[index] = tensor.IsBool ? (value != 0 ? 1 : 0) : (long)value;
        }

        /// <summary>
        /// The sizes before, along and after <paramref name="axis"/>
        /// </summary>
        private static (int Outer, int Length, int Inner) AroundAxis(int[] shape, int axis) =>
            (OnnxTensor.Size(shape[..axis]), shape[axis], OnnxTensor.Size(shape[(axis + 1)..]));

        private static OnnxTensor CumulativeSum(OnnxTensor x, OnnxTensor axisTensor, bool exclusive, bool reverse)
        {
            if (axisTensor.Length != 1) throw new InvalidOperationException("The axis of CumSum must be a single value");
            int axis = Axis(axisTensor.ToLongs()[0], x.Rank);
            var (outer, length, inner) = AroundAxis(x.Shape, axis);

            OnnxTensor output = x.Like(x.Shape);
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    double sum = 0;
                    for (int step = 0; step < length; step++)
                    {
                        int k = reverse ? length - 1 - step : step;
                        int index = (((o * length) + k) * inner) + i;
                        double value = x[index];
                        if (!exclusive) sum += value;
                        Set(output, index, sum);
                        if (exclusive) sum += value;
                    }
                }
            }

            return output;
        }

        /// <summary>
        /// The <c>k</c> largest (or smallest) values along the axis and their indices; equal values keep the lower index
        /// first, as the specification asks
        /// </summary>
        private static OnnxTensor[] TopK(OnnxNode node, OnnxTensor x, OnnxTensor kTensor)
        {
            if (kTensor.Length != 1) throw new InvalidOperationException("K of TopK must be a single value");
            int axis = Axis(Int(node, "axis", -1), x.Rank);
            bool largest = Int(node, "largest", 1) != 0;
            var (outer, length, inner) = AroundAxis(x.Shape, axis);
            long k = kTensor.ToLongs()[0];
            if (k < 0 || k > length) throw new InvalidOperationException($"K of TopK is {k} for an axis of {length}");

            int[] shape = x.Shape.Select((s, i) => i == axis ? (int)k : s).ToArray();
            OnnxTensor values = x.Like(shape), indices = OnnxTensor.Integers(shape);
            int[] order = new int[length];
            double[] keys = new double[length];
            for (int o = 0; o < outer; o++)
            {
                for (int i = 0; i < inner; i++)
                {
                    for (int j = 0; j < length; j++)
                    {
                        order[j] = j;
                        keys[j] = x[(((o * length) + j) * inner) + i];
                    }

                    // a stable sort keeps equal values in index order
                    int[] sorted = order.OrderBy(j => largest ? -keys[j] : keys[j]).ToArray();
                    for (int j = 0; j < k; j++)
                    {
                        int target = (((o * (int)k) + j) * inner) + i;
                        Set(values, target, keys[sorted[j]]);
                        indices.Int64Data[target] = sorted[j];
                    }
                }
            }

            return new[] { values, indices };
        }

        /// <summary>
        /// The flat index of the data element that <paramref name="position"/> of the indices tensor names along
        /// <paramref name="axis"/>
        /// </summary>
        private static int ElementIndex(int[] dataShape, int[] dataStrides, int[] indexStrides, int axis, int position, long index)
        {
            int size = dataShape[axis];
            long along = index < 0 ? index + size : index;
            if (along < 0 || along >= size) throw new InvalidOperationException($"Index {index} is outside a dimension of {size}");

            int flat = 0, rest = position;
            for (int d = 0; d < dataShape.Length; d++)
            {
                int coordinate = rest / indexStrides[d];
                rest %= indexStrides[d];
                if (d != axis && coordinate >= dataShape[d]) throw new InvalidOperationException("The indices are larger than the data outside the axis");
                flat += (d == axis ? (int)along : coordinate) * dataStrides[d];
            }

            return flat;
        }

        private static OnnxTensor GatherElements(OnnxTensor data, OnnxTensor indices, long axisAttribute)
        {
            if (indices.Rank != data.Rank) throw new InvalidOperationException("GatherElements needs indices of the same rank as the data");
            int axis = Axis(axisAttribute, data.Rank);
            int[] dataStrides = Strides(data.Shape), indexStrides = Strides(indices.Shape);
            long[] positions = indices.ToLongs();

            OnnxTensor output = data.Like(indices.Shape);
            for (int p = 0; p < positions.Length; p++)
            {
                Set(output, p, data[ElementIndex(data.Shape, dataStrides, indexStrides, axis, p, positions[p])]);
            }

            return output;
        }

        private static OnnxTensor ScatterElements(OnnxTensor data, OnnxTensor indices, OnnxTensor updates, long axisAttribute, string reduction)
        {
            if (indices.Rank != data.Rank || !indices.Shape.SequenceEqual(updates.Shape))
                throw new InvalidOperationException("ScatterElements needs indices of the data's rank and updates of their shape");

            Func<double, double, double> combine = reduction switch
            {
                "none" => (_, u) => u,
                "add" => (a, u) => a + u,
                "mul" => (a, u) => a * u,
                "max" => Math.Max,
                "min" => Math.Min,
                _ => throw new NotSupportedException($"ScatterElements reduction {reduction} is not supported"),
            };

            int axis = Axis(axisAttribute, data.Rank);
            int[] dataStrides = Strides(data.Shape), indexStrides = Strides(indices.Shape);
            long[] positions = indices.ToLongs();

            OnnxTensor output = data.Like(data.Shape);
            for (int i = 0; i < data.Length; i++) Set(output, i, data[i]);
            for (int p = 0; p < positions.Length; p++)
            {
                int target = ElementIndex(data.Shape, dataStrides, indexStrides, axis, p, positions[p]);
                Set(output, target, combine(output[target], updates[p]));
            }

            return output;
        }
    }
}

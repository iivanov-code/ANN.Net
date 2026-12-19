using System;

namespace ANN.Net.Data.Augmentation
{
    /// <summary>
    /// What a shift, crop or translation puts where the sample has no values
    /// </summary>
    public enum PaddingMode
    {
        /// <summary>
        /// A constant (the fill value, 0 by default)
        /// </summary>
        Constant,

        /// <summary>
        /// The values mirrored at the border, without repeating the border value (d c b | a b c d | c b a)
        /// </summary>
        Reflect,

        /// <summary>
        /// The border value repeated (a a | a b c d | d d)
        /// </summary>
        Replicate,

        /// <summary>
        /// The values of the other side, as if the sample repeated (c d | a b c d | a b)
        /// </summary>
        Wrap
    }

    /// <summary>
    /// Geometric operations on flattened NCDHW samples; every one returns a new array
    /// </summary>
    internal static class Geometry
    {
        /// <summary>
        /// Mirrors along an axis: 0 depth, 1 height (rows), 2 width (columns)
        /// </summary>
        public static Quad[] Flip(Quad[] x, SampleShape s, int axis)
        {
            var result = new Quad[x.Length];
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = 0; d < s.Depth; d++)
                {
                    for (int r = 0; r < s.Height; r++)
                    {
                        for (int k = 0; k < s.Width; k++)
                        {
                            int fd = axis == 0 ? s.Depth - 1 - d : d, fr = axis == 1 ? s.Height - 1 - r : r, fk = axis == 2 ? s.Width - 1 - k : k;
                            result[s.Index(c, d, r, k)] = x[s.Index(c, fd, fr, fk)];
                        }
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// The value at depth, row and column (d + dz, r + dy, k + dx) of the input for every position, padded by
        /// <paramref name="mode"/> outside
        /// </summary>
        public static Quad[] Shift(Quad[] x, SampleShape s, int dz, int dy, int dx, PaddingMode mode, float fill)
        {
            var result = new Quad[x.Length];
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = 0; d < s.Depth; d++)
                {
                    int sd = Pad(d + dz, s.Depth, mode);
                    for (int r = 0; r < s.Height; r++)
                    {
                        int sr = Pad(r + dy, s.Height, mode);
                        for (int k = 0; k < s.Width; k++)
                        {
                            int sk = Pad(k + dx, s.Width, mode);
                            result[s.Index(c, d, r, k)] = sd < 0 || sr < 0 || sk < 0 ? fill : x[s.Index(c, sd, sr, sk)];
                        }
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// The index an outside index reads, or -1 for the constant
        /// </summary>
        internal static int Pad(int i, int size, PaddingMode mode)
        {
            if (i >= 0 && i < size) return i;
            switch (mode)
            {
                case PaddingMode.Reflect:
                    if (size == 1) return 0;
                    int period = 2 * (size - 1);
                    int m = ((i % period) + period) % period;
                    return m < size ? m : period - m;
                case PaddingMode.Replicate:
                    return i < 0 ? 0 : size - 1;
                case PaddingMode.Wrap:
                    return ((i % size) + size) % size;
                default:
                    return -1;
            }
        }

        /// <summary>
        /// Rotates every frame by <paramref name="turns"/> quarter turns counter-clockwise (as numpy's rot90); odd turns
        /// need square frames
        /// </summary>
        public static Quad[] Rotate90(Quad[] x, SampleShape s, int turns)
        {
            turns = ((turns % 4) + 4) % 4;
            if (turns % 2 == 1 && s.Height != s.Width) throw new ArgumentException($"Quarter turns need square frames, not {s.Height}x{s.Width}", nameof(s));

            var result = new Quad[x.Length];
            int n = s.Height, w = s.Width;
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = 0; d < s.Depth; d++)
                {
                    for (int r = 0; r < n; r++)
                    {
                        for (int k = 0; k < w; k++)
                        {
                            (int sr, int sk) = turns switch
                            {
                                0 => (r, k),
                                1 => (k, w - 1 - r),
                                2 => (n - 1 - r, w - 1 - k),
                                _ => (n - 1 - k, r)
                            };
                            result[s.Index(c, d, r, k)] = x[s.Index(c, d, sr, sk)];
                        }
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// Rotates every frame by <paramref name="degrees"/> counter-clockwise about its centre with bilinear sampling;
        /// positions that come from outside take <paramref name="fill"/>
        /// </summary>
        public static Quad[] Rotate(Quad[] x, SampleShape s, double degrees, float fill)
        {
            double radians = degrees * Math.PI / 180, cos = Math.Cos(radians), sin = Math.Sin(radians);
            double cy = (s.Height - 1) / 2.0, cx = (s.Width - 1) / 2.0;
            var result = new Quad[x.Length];
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = 0; d < s.Depth; d++)
                {
                    for (int r = 0; r < s.Height; r++)
                    {
                        for (int k = 0; k < s.Width; k++)
                        {
                            double sx = cx + (cos * (k - cx)) - (sin * (r - cy));
                            double sy = cy + (sin * (k - cx)) + (cos * (r - cy));
                            result[s.Index(c, d, r, k)] = Bilinear(x, s, c, d, sy, sx, fill);
                        }
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// The region of <paramref name="height"/> x <paramref name="width"/> at (<paramref name="top"/>,
        /// <paramref name="left"/>) of every frame, resized to the whole frame with bilinear sampling (pixel centres
        /// aligned, as align_corners=False)
        /// </summary>
        public static Quad[] ResizeCrop(Quad[] x, SampleShape s, int top, int left, int height, int width)
        {
            var result = new Quad[x.Length];
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = 0; d < s.Depth; d++)
                {
                    for (int r = 0; r < s.Height; r++)
                    {
                        double sy = Math.Clamp(top + ((r + 0.5) * height / s.Height) - 0.5, top, top + height - 1);
                        for (int k = 0; k < s.Width; k++)
                        {
                            double sx = Math.Clamp(left + ((k + 0.5) * width / s.Width) - 0.5, left, left + width - 1);
                            result[s.Index(c, d, r, k)] = Bilinear(x, s, c, d, sy, sx, 0);
                        }
                    }
                }
            }

            return result;
        }

        /// <summary>
        /// Bilinear interpolation of the frame at a fractional row and column; neighbours outside count as
        /// <paramref name="fill"/>
        /// </summary>
        internal static float Bilinear(Quad[] x, SampleShape s, int c, int d, double row, double column, float fill)
        {
            int r0 = (int)Math.Floor(row), k0 = (int)Math.Floor(column);
            double fr = row - r0, fk = column - k0;
            if (fr < 1e-9) fr = 0;
            if (fk < 1e-9) fk = 0;

            double At(int r, int k) => r < 0 || r >= s.Height || k < 0 || k >= s.Width ? fill : (float)x[s.Index(c, d, r, k)];

            double top = fk == 0 ? At(r0, k0) : ((1 - fk) * At(r0, k0)) + (fk * At(r0, k0 + 1));
            if (fr == 0) return (float)top;
            double bottom = fk == 0 ? At(r0 + 1, k0) : ((1 - fk) * At(r0 + 1, k0)) + (fk * At(r0 + 1, k0 + 1));
            return (float)(((1 - fr) * top) + (fr * bottom));
        }

        /// <summary>
        /// Sets every channel of the box [start, start + length) on each axis (depth, height, width) to the values of
        /// <paramref name="source"/>, or to <paramref name="fill"/> without one
        /// </summary>
        public static void Paste(Quad[] target, SampleShape s, (int Start, int Length)[] box, Quad[] source, Func<float> fill)
        {
            for (int c = 0; c < s.Channels; c++)
            {
                for (int d = box[0].Start; d < box[0].Start + box[0].Length; d++)
                {
                    for (int r = box[1].Start; r < box[1].Start + box[1].Length; r++)
                    {
                        for (int k = box[2].Start; k < box[2].Start + box[2].Length; k++)
                        {
                            int i = s.Index(c, d, r, k);
                            target[i] = source == null ? fill() : source[i];
                        }
                    }
                }
            }
        }
    }
}

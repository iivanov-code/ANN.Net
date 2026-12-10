using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace ANN.Net.Onnx
{
    /// <summary>
    /// Minimal Protocol Buffers decoder, enough to read ONNX models: every field of a message as its number, wire type
    /// and value
    /// </summary>
    internal ref struct ProtoReader
    {
        public const int VarintType = 0;
        public const int Fixed64Type = 1;
        public const int LengthDelimitedType = 2;
        public const int Fixed32Type = 5;

        private readonly ReadOnlySpan<byte> data;
        private int position;

        public ProtoReader(ReadOnlySpan<byte> data)
        {
            this.data = data;
            this.position = 0;
        }

        public int Field { get; private set; }

        public int WireType { get; private set; }

        /// <summary>
        /// Moves to the next field; false at the end of the message
        /// </summary>
        public bool Next()
        {
            if (position >= data.Length) return false;

            ulong tag = Varint();
            Field = (int)(tag >> 3);
            WireType = (int)(tag & 7);
            if (Field == 0) throw new InvalidDataException("Invalid protobuf field number 0");
            return true;
        }

        public long Int64()
        {
            Require(VarintType);
            return unchecked((long)Varint());
        }

        public float Float()
        {
            Require(Fixed32Type);
            float value = BinaryPrimitives.ReadSingleLittleEndian(Take(4));
            return value;
        }

        public ReadOnlySpan<byte> Bytes()
        {
            Require(LengthDelimitedType);
            ulong length = Varint();
            if (length > (ulong)(data.Length - position)) throw new InvalidDataException("A protobuf field is longer than its message");
            return Take((int)length);
        }

        public string String() => Encoding.UTF8.GetString(Bytes());

        /// <summary>
        /// A repeated varint field, packed or one value per field
        /// </summary>
        public void Int64s(List<long> values)
        {
            if (WireType != LengthDelimitedType)
            {
                values.Add(Int64());
                return;
            }

            var packed = new ProtoReader(Bytes());
            while (packed.position < packed.data.Length) values.Add(unchecked((long)packed.Varint()));
        }

        /// <summary>
        /// A repeated float field, packed or one value per field
        /// </summary>
        public void Floats(List<float> values)
        {
            if (WireType != LengthDelimitedType)
            {
                values.Add(Float());
                return;
            }

            ReadOnlySpan<byte> packed = Bytes();
            if (packed.Length % 4 != 0) throw new InvalidDataException("Invalid packed floats");
            for (int i = 0; i < packed.Length; i += 4) values.Add(BinaryPrimitives.ReadSingleLittleEndian(packed.Slice(i, 4)));
        }

        /// <summary>
        /// A repeated double field, packed or one value per field
        /// </summary>
        public void Doubles(List<double> values)
        {
            if (WireType != LengthDelimitedType)
            {
                Require(Fixed64Type);
                values.Add(BinaryPrimitives.ReadDoubleLittleEndian(Take(8)));
                return;
            }

            ReadOnlySpan<byte> packed = Bytes();
            if (packed.Length % 8 != 0) throw new InvalidDataException("Invalid packed doubles");
            for (int i = 0; i < packed.Length; i += 8) values.Add(BinaryPrimitives.ReadDoubleLittleEndian(packed.Slice(i, 8)));
        }

        public void Skip()
        {
            switch (WireType)
            {
                case VarintType:
                    Varint();
                    break;
                case Fixed64Type:
                    Take(8);
                    break;
                case LengthDelimitedType:
                    Bytes();
                    break;
                case Fixed32Type:
                    Take(4);
                    break;
                default:
                    throw new InvalidDataException($"Unsupported protobuf wire type {WireType}");
            }
        }

        private void Require(int wireType)
        {
            if (WireType != wireType) throw new InvalidDataException($"Protobuf field {Field} has wire type {WireType}, expected {wireType}");
        }

        private ReadOnlySpan<byte> Take(int count)
        {
            if (count > data.Length - position) throw new InvalidDataException("The protobuf message ends too early");
            ReadOnlySpan<byte> result = data.Slice(position, count);
            position += count;
            return result;
        }

        private ulong Varint()
        {
            ulong result = 0;
            for (int shift = 0; shift < 64; shift += 7)
            {
                if (position >= data.Length) throw new InvalidDataException("The protobuf message ends inside a number");
                byte b = data[position++];
                result |= (ulong)(b & 0x7F) << shift;
                if ((b & 0x80) == 0) return result;
            }

            throw new InvalidDataException("Invalid protobuf number");
        }
    }
}

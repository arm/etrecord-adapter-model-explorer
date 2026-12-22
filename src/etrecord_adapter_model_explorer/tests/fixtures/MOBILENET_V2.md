<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# MobileNetV2 test data

The Core ML ETRecord is a graph inspection fixture. Its original exported
graph, debug handles and Core ML delegate mapping are preserved. The state
and example input are synthetic. Do not use it to measure model accuracy.

The replacement tensors were created from the graph signature and shapes
using a CPU PyTorch 2.12.1 generator seeded with 42. In signature order,
multidimensional parameters use a normal distribution with mean 0 and
standard deviation 0.02. Batch normalization weights and running variances
are ones. Biases, running means and batch counters are zeros. The example
input uses the same generator and a standard normal distribution.

The ETDump provider uses a byte-identical copy of this ETRecord.

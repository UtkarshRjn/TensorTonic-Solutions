# Vector Addition

Vector addition combines matching values in two ordered sequences and keeps each result in its original position. For example, a weather station records a temperature every hour. A second vector holds a correction for each reading because the instrument drifted during the day. If the reading at noon was 18 degrees and its correction was $-0.5$, the corrected reading is 17.5 degrees. You could work that out even if someone covered every other hour on the page.

That independence is what makes vector addition a useful first CUDA kernel. A **kernel** is a function that runs on the GPU. Many executions of the same function can work on different hours at once. Each execution is called a **thread**. The addition takes very little thought. The interesting question is how all those threads know which hour belongs to them.

## What one result depends on

Call the readings $A$, the corrections $B$ and the corrected readings $C$. Each vector is an ordered sequence with the same number of positions, called its length $N$. A position has an integer label called an index. Counting starts at zero, so the fourth reading has index three.

For every valid position $i$, the relationship is

$$
C_i = A_i + B_i
$$

The subscript plays the same role as the hour on the weather report. Follow one subscript across all three vectors and you have everything needed to check one result. The values themselves can be positive, negative, fractional or repeated.

| Index | Reading and correction | Corrected reading |
| --- | --- | --- |
| 0 | $16 + 0.25$ | 16.25 |
| 1 | $16 - 0.75$ | 15.25 |
| 2 | $17.5 + 0$ | 17.5 |
| 3 | $18 - 0.5$ | 17.5 |
| 4 | $19 + 1$ | 20 |

The two readings of 16 have different corrections. Looking up a correction by the temperature would leave you guessing which one to use. Conversely, the two results of 17.5 both need a place in the output. Equal values can represent different hours.

This pattern is called an **elementwise map**. An operation applies separately to each position and preserves the length and order of the data. Adding up all the corrected readings to produce one daily total would need a different pattern because several positions would contribute to the same answer.

## What the starter supplies

CUDA programs often have a part that runs on the CPU, called the host, and a part that runs on the GPU, called the device. In this exercise the host already has the information needed to launch the kernel. A launch asks the device to run a certain arrangement of threads with the given arguments.

The starter passes the same length and the same three buffer addresses to every thread. A **buffer** is a region of memory set aside for data. An address tells the device where that region begins. The first address points to the beginning of the entire first vector, even for a thread responsible for a reading several thousand places into it.

Each argument has a distinct role in the task.

- **The two input buffers** contain the original measurements and corrections. Both remain available unchanged after the calculation.
- **The output buffer** already has room for the corrected readings. Its previous contents carry no information about the answer.
- **The length** tells you how many elements belong to each buffer. It says nothing about which thread is currently running.

A thread can work out a sum privately without any other thread seeing it. For that sum to become part of the answer, it has to reach the corresponding position in the supplied output buffer. Printing it or keeping it in a private variable would leave that position untouched.

## Why a thread has two coordinates

The host arranges threads into groups called **blocks**. All the blocks in this launch together form a **grid**. Both are one dimensional here, so you can draw the grid as a row of equal boxes, each containing a row of numbered seats.

Seat numbers start over in each box. With four seats per box, the first box contains seats zero through three. So does the second box. The seat number tells a thread where it sits within its own block, while the block number distinguishes seats with the same number in different boxes.

| Block number | Local seats | Positions in the whole row |
| --- | --- | --- |
| 0 | 0 through 3 | 0 through 3 |
| 1 | 0 through 3 | 4 through 7 |
| 2 | 0 through 3 | 8 through 11 |

Consider seat two of block two. There are two complete boxes to its left, holding eight seats. Within its own box, two more seats come before it. Ten seats precede it altogether, so its position in the whole row is ten.

Try the reverse question for position seven. The first box accounts for four earlier positions. Position seven is the last seat of the next box, giving block one and seat three. Moving one position to the right reaches seat zero again, this time in block two.

This is a useful way to understand the quantities available inside a kernel. The block number counts groups, the block width counts threads per group and the local number counts positions within a group. Quantities in different units need care when you combine them. Advancing by one block here moves four positions along the row.

## How the actual launch covers the vector

The starter uses 256 threads per block. Drawing four seats was a convenience for working on paper. The same reasoning now gives positions zero through 255 to the first block, with the next block starting at 256.

The host can launch only whole blocks in this arrangement. Consider a vector of 259 readings. One block would leave three readings without owners. Two blocks provide 512 seats, enough to cover the readings with 253 seats left over. The extra seats exist even though the buffers still have exactly 259 elements each.

| Position | Block and local seat | Meaning |
| --- | --- | --- |
| 255 | 0 and 255 | Last reading of the first block |
| 256 | 1 and 0 | First reading of the second block |
| 258 | 1 and 2 | Final reading |
| 259 | 1 and 3 | First unused seat |

Position 259 is particularly revealing. It has the same number as the length, but counting from zero has already used up all 259 readings by position 258. There is no measurement, correction or output space assigned to the next seat.

A thread in an unused seat has no business reading either input, even if it discards the sum later. Device memory beyond the end of a buffer could belong to something else. A bad read can appear to work on one run and cause an error on another. The boundary applies to every access.

## Coverage and ownership

Two questions let you evaluate a proposed assignment of work without running it. Does every valid position have an owner? Can two threads believe they own the same position? In this exercise you want exactly one owner per valid result.

Consider an assignment that uses only the local seat. The first block would produce the right sums. The first three seats of block one would then revisit positions zero, one and two. The last three readings would have no owners at all. Even if the repeated writes happened to leave the correct numbers at the beginning, the end would still be missing.

There is a second way to go wrong. A thread could select the correct pair of inputs and use only its local seat for the destination. Now the second block would send different sums to places already claimed by the first. When threads write the same location without coordination, the competing accesses create a **data race**. You cannot rely on which value will be there afterwards.

A simple paper check is to draw an arrow from each input pair to its destination. For vector addition every arrow should stay in its own column. An empty column exposes a missed output. Two arrows ending together expose a collision, even when the numbers happen to match.

## Why results stay in order

Block numbers describe where the work belongs. The device is free to schedule blocks in a different order. In the weather example an afternoon reading might be corrected before a morning reading. The morning result still belongs at the earlier address.

Consider the five readings again with four seats per block. The second block has just one useful seat and could finish its work while the first block still has additions left. At that moment the final position might contain 20 while earlier positions still contain old data. Once all work finishes, the complete sequence is the same regardless of completion order.

No thread needs a sum produced by a neighbor, so there is no reason for threads to wait for each other during the addition. Waiting for the entire calculation to finish before inspecting the output is a different concern. The supplied host wrapper already includes a wait after launching the kernel.

This distinction also explains why adding a wait inside a block cannot repair the missing last three readings in the earlier example. Every thread would still believe it owned the wrong position after the wait. The defect is in the assignment of work.

## What contiguous storage buys you

Each element here is a 32 bit floating point value, often called float32. Eight bits make a byte, so each element occupies four bytes. Contiguous storage means the next element begins immediately after the current one. Position three begins twelve bytes from the start of its own buffer.

The distance in bytes helps explain performance, while the position itself counts elements. The three buffers can start at completely different addresses. Their matching positions have equal distances from their respective starts, which is all the correspondence requires.

CUDA groups threads within a block into sets of 32 called **warps**. When neighboring threads in a warp request neighboring readings at the same time, the hardware can combine their requests into a small number of memory transactions. This is called **coalescing**. A full warp reading 32 consecutive float32 measurements requests 128 bytes of useful data.

Picture the same 32 measurements scattered across 32 distant regions. The device might have to fetch many separate chunks of memory to deliver the same useful values. Contiguous storage and a suitable assignment of positions work together to avoid that waste. The exact traffic also depends on where the requested region begins and what data is already nearby in a cache.

## Counting the work in one sum

For each corrected temperature the device needs four bytes from the readings, four from the corrections and four for the destination. That gives twelve bytes of useful data movement for one addition. At a million positions the corresponding total is twelve million bytes.

This ratio helps explain why large vector additions often depend heavily on memory bandwidth, the amount of data that can move in a given time. A faster arithmetic unit can do little while it waits for the next pair of operands. Other warps with work ready can use the device while some wait for data.

The count is a model of what the operation requests. Actual traffic at the memory chips can differ because of caching and the size of transactions. For five readings even the time spent starting the kernel can outweigh the time spent moving values. A small example is useful for understanding correctness without serving as a performance prediction.

## Finding the first broken pair

A useful diagnostic vector has a recognizable pattern. Let the first input hold the position number and give every correction the value ten, except for a correction of fifty at position 256. For length 259, the answers around the block boundary should read 265, 306, 267 and 268 starting at position 255.

If position 256 contains ten, the calculation may have paired the first reading and first correction again. A result of 266 would preserve the reading but miss the special correction. A result of fifty would fit the special correction combined with reading zero. Each observation gives you a different question to ask about the input addresses.

Changing only the special correction should change exactly one output. This check works even if you cannot easily calculate every sum in a long vector. It follows directly from the independence that made parallel execution possible in the first place.

## Common mistakes to avoid

- **Counting the length as a valid position.** A vector of 259 readings ends at index 258, so the next seat has no corresponding memory.
- **Using only the local seat.** Repeated seat numbers send later blocks back to the beginning of the vector.
- **Protecting only the destination.** An unused seat can already have read beyond either input before it skips the write.
- **Adding to the previous output.** Old contents of the supplied buffer introduce a third value into a sum that depends on exactly two inputs.
- **Relying on completion order.** A block that finishes first may own positions near the end of the vector.
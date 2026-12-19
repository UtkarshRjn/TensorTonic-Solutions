# Comparing departments for one ticket

A customer needs help with a refund. The routing model considers billing, delivery and technical support. A probability for billing tells us how strongly billing competes with the other departments for this particular ticket.

## Who competes for the same probability

Suppose the three departments receive relative weights of 2, 1 and 1. Together they have four parts, so billing receives half of the probability. Adding a second customer to the queue gives us a new routing decision. It should leave the first customer’s four parts alone.

In a table of scores, the axis that shares the total determines which entries compete. A probability distribution over customers answers a different question about which customer is most likely to need billing.

## Large scores and small differences

Softmax turns scores into positive weights by exponentiating them. Increasing every score for one ticket by the same amount multiplies all its weights by the same factor. This factor cancels when the weights are divided by their sum.

A computer has a finite range of numbers. Large positive scores can produce infinite weights, and very negative scores can make every weight round to zero. The gaps between scores can still be small and meaningful in both cases.
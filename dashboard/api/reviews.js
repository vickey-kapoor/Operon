// GET /api/reviews: why the tasks of a reviewed OSWorld full-list pass failed (KAN-681, server/reviews.js, table
// run_reviews). `reviews` is null when the table could not be read.
import { handle } from "../server/db.js";
import { readReviews } from "../server/reviews.js";

export default function handler(req, res) {
  return handle(req, res, async () => ({ reviews: await readReviews() }));
}

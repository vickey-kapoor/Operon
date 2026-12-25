// GET /api/bill: what Operon is charged each month (KAN-514). It comes from Global Config, not the database;
// server/db.js only gives the shared response handling.
import { handle } from "../server/db.js";
import { readBill } from "../server/bill.js";

export default function handler(req, res) {
  return handle(res, () => readBill());
}

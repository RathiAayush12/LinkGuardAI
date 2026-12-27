# How we built our test cases

`tools/generator.py` (seed 42) writes 5,000 invented applications over 90 days. 350 (7%) belong to 10 rings of 13 to 53 members. Names come from Faker and indic-faker; everything else is our own simulation. No real customer data is used.

Attack family: shared payout account (different people, phones and SIMs paid into a few accounts)
Attack family: device reuse (a few phones submit many identities, each with a fresh SIM)
Attack family: SIM reuse and rotation (a small pool of SIMs moves between phones and identities)
Attack family: coordinated application burst (a web of weak links, with no central identifier, applying within hours)

**Why it is realistic.** Rings hide. They change identifiers, reuse tweaked names and birth dates, sometimes stay in one district, and some spread over weeks. About 3% of members share nothing at all, so no method can link them.

Legitimate applicants also share things, so sharing alone is not proof:

- 13% of rows are repeat borrowers, some with a new phone, SIM or bank account.
- 7% are families on one phone, some with one SIM or bank account.
- 4% come through service centres, where one device serves 8 to 35 strangers.
- 2% are linked by a second-hand phone or recycled number.
- Some rings touch a service centre, another ring or an innocent buyer of their phone.

**Assumptions.** Every rate is an engineering choice, not a measured fraud statistic. Applicants use PIN codes outside the metros. Row order and ids carry no information. Only the 11 permitted columns exist, so there are no contacts, call logs or SMS.

**Check it.** `python testcases/tools/validate.py` tests the format rules, and `python testcases/tools/score.py` applies the published scoring formula.

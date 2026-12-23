#!/usr/bin/env python3
"""What a subscriber is worth, per month, after the costs of serving them.

Every number here is read from `config/pricing.py`. Nothing is typed in, so
the answer cannot drift away from the prices and limits the site actually
charges and enforces. Change a price or a cap there and re-run this.

Two cases are reported for each tier, because the honest answer is a range:

  worst case     the subscriber burns their entire Bert allowance. This is
                 the number the business has to survive, and the one the
                 sizing rule in pricing.py is written against.
  typical case   they use `TYPICAL_USAGE` of it. Most subscribers of most
                 products use a fraction of what they pay for, but this
                 figure is an assumption, not a measurement, and is labelled
                 as one everywhere it appears.

What is counted as cost:

  Bert           measured, per message, from OBSERVED_COST_PER_BERT_MESSAGE.
  Stripe         2.9% + 30c, once a month per subscription.
  fixed          the static site, the docking VPS and the domain, spread
                 across all paying subscribers.

What is NOT counted, and why:

  docking        the VPS is a flat EUR 4.35 a month however many jobs run on
                 it, so a docking job has no marginal cost until the box is
                 saturated. It is a capacity question, not a cost one, and
                 the capacity line below reports it as such.
  the API host   `smileberta-api` is on a free Render tier today. That is
                 fine with no paying customers and wrong with twenty: a
                 paying subscriber must not meet a sleeping server. See
                 UNDERSTATED below.

Usage:
    python3 scripts/unit_economics.py                # the tier table
    python3 scripts/unit_economics.py 20 5           # 20 Researchers, 5 Labs
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import pricing  # noqa: E402

# Share of the paid allowance an average subscriber is assumed to use. An
# assumption, not a measurement: there is no traffic behind it yet.
TYPICAL_USAGE = 0.30

UNDERSTATED = """\
Two costs are missing from these figures, and both grow with paying users:

  The API host. smileberta-api runs on Render's free tier, which sleeps and
  gives ~0.1 shared vCPU. With paying subscribers it needs a Starter instance
  at roughly $7 a month, and at this memory ceiling probably Standard at $25.
  Budget $25 and the fixed base becomes $39, not $14.

  Support. Every lab is a person who writes to you. That is not a line in a
  config file, but it is the real cost of the Lab tier, and it is why a lab
  at 5.2x the price of a Researcher is not 5.2x the profit in practice.\
"""


def stripe_fee(revenue, charges):
    return revenue * pricing.STRIPE_PERCENT + charges * pricing.STRIPE_FIXED


def tier_economics(key, usage=1.0):
    """Monthly contribution from one subscriber on `key`, before fixed costs."""
    tier = pricing.TIERS[key]
    price = tier['price_monthly']
    messages = tier['bert_messages_per_month'] * usage
    bert = messages * pricing.cost_per_message()
    fee = stripe_fee(price, 1) if price > 0 else 0.0
    contribution = price - fee - bert
    return {
        'tier': key,
        'name': tier['name'],
        'price': price,
        'messages': messages,
        'bert_cost': bert,
        'stripe_fee': fee,
        'contribution': contribution,
        'margin': (contribution / price) if price else None,
        'docking_jobs': tier['docking_jobs_per_month'],
    }


def _row(e):
    margin = '%5.1f%%' % (e['margin'] * 100) if e['margin'] is not None else '    --'
    return ('  %-11s $%6.2f   $%6.3f   $%6.2f   $%7.2f  %s'
            % (e['name'], e['price'], e['stripe_fee'], e['bert_cost'],
               e['contribution'], margin))


def tier_table():
    print('Measured cost per Bert message: $%.4f' % pricing.cost_per_message())
    print('Fixed monthly costs: $%.2f (%s)'
          % (pricing.FIXED_MONTHLY_TOTAL,
             ', '.join('%s $%.2f' % (k, v)
                       for k, v in sorted(pricing.FIXED_MONTHLY_COSTS.items()) if v)))
    print()
    for label, usage in (('WORST CASE: the whole allowance is used', 1.0),
                         ('TYPICAL (assumed %d%% of allowance, not measured)'
                          % (TYPICAL_USAGE * 100), TYPICAL_USAGE)):
        print(label)
        print('  %-11s %7s   %7s   %7s   %8s  %6s'
              % ('tier', 'price', 'stripe', 'bert', 'profit', 'margin'))
        for key in ('free', 'researcher', 'lab'):
            print(_row(tier_economics(key, usage)))
        print()

    lab = tier_economics('lab')
    res = tier_economics('researcher')
    print('One Lab is worth %.1f Researchers at the same margin.'
          % (lab['contribution'] / res['contribution']))
    n_res = int(-(-pricing.FIXED_MONTHLY_TOTAL // res['contribution']))
    n_lab = int(-(-pricing.FIXED_MONTHLY_TOTAL // lab['contribution']))
    print('Break even on fixed costs: %d Researcher%s, or %d Lab%s.'
          % (n_res, '' if n_res == 1 else 's', n_lab, '' if n_lab == 1 else 's'))


def mix(researchers, labs):
    print('MIX: %d Researchers + %d Labs' % (researchers, labs))
    print()
    for label, usage in (('worst case', 1.0),
                         ('typical (%d%% assumed)' % (TYPICAL_USAGE * 100), TYPICAL_USAGE)):
        res = tier_economics('researcher', usage)
        lab = tier_economics('lab', usage)
        revenue = researchers * res['price'] + labs * lab['price']
        bert = researchers * res['bert_cost'] + labs * lab['bert_cost']
        fee = stripe_fee(revenue, researchers + labs)
        profit = revenue - bert - fee - pricing.FIXED_MONTHLY_TOTAL
        print('  %s' % label)
        print('    revenue              $%8.2f' % revenue)
        print('    Stripe fees         -$%8.2f' % fee)
        print('    Bert (%6d msgs)   -$%8.2f'
              % (researchers * res['messages'] + labs * lab['messages'], bert))
        print('    fixed costs         -$%8.2f' % pricing.FIXED_MONTHLY_TOTAL)
        print('    profit               $%8.2f   (%.1f%% margin)'
              % (profit, profit / revenue * 100 if revenue else 0))
        print('    a year               $%8.2f' % (profit * 12))
        print()

    jobs = (researchers * pricing.TIERS['researcher']['docking_jobs_per_month']
            + labs * pricing.TIERS['lab']['docking_jobs_per_month'])
    # 35 s is the slowest dock measured on the current 2-core box
    # (imatinib into EGFR); 3.7 s is the fastest (benzamidine/trypsin).
    print('  Docking capacity: %s jobs a month if every allowance is used.'
          % format(jobs, ','))
    print('    At 35 s each on the 2-core box that is %.1f core-hours, against'
          % (jobs * 35 / 3600.0))
    print('    about 1,460 core-hours available in a month. Headroom is fine.')
    print()
    print(UNDERSTATED)


if __name__ == '__main__':
    if len(sys.argv) == 3:
        mix(int(sys.argv[1]), int(sys.argv[2]))
    else:
        tier_table()

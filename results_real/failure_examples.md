# Observed failure examples (0.5B LoRA, full data)
Sampled from the first wrong predictions of two runs. Format: query | gold intent | predicted intent.

- If I only have 1 other US card, can you take it? | supported_cards_and_currencies | visa_or_mastercard
- I made an out of country transfer and it hasn't went through yet. | balance_not_updated_after_bank_transfer | pending_transfer
- Is using my card free? | card_payment_fee_charged | order_physical_card
- Am I allowed to use any card to make a payment? | visa_or_mastercard | supported_cards_and_currencies
- Is GBP a supported currency? | receiving_money | exchange_via_app
- Can i get a single use virtual card | get_disposable_virtual_card | getting_virtual_card
- how do i get a virtual card for one time use | get_disposable_virtual_card | getting_virtual_card
- How long does a transfer take to be confirmed? | pending_transfer | balance_not_updated_after_bank_transfer
- I will need to get a new card soon, how do I order? | card_about_to_expire | contactless_not_working
- I've tried my card a bunch of times and it never worked. | card_not_working | declined_card_payment

Pattern: most errors are between near-synonymous intents (virtual-card variants, pending vs not-updated transfers, card-support questions) or queries whose label is arguably ambiguous.

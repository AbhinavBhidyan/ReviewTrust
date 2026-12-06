# ReviewTrust Phase 1 — Error Analysis Report

- **Test samples:** 238
- **False positives (Truthful predicted as Deceptive):** 12
- **False negatives (Deceptive predicted as Truthful):** 11

## Representative False Positives
- `pos_t_omni_fold3_12` (positive, 144 words, uncalibrated_prob=0.6508): "My husband and I had a wonderful stay at the Omni Chicago Hotel. I had contacted the customer service representative prior to our stay to request a quiet suite. When we arrived, she greeted us and confirmed that we were getting exactly w..."
- `pos_t_omni_fold3_15` (positive, 166 words, uncalibrated_prob=0.6321): "At the last minute, my son and I decided to take a quick trip to Chicago to see the Cubs. After checking Priceline I decided to book the Omni because of the great price for airfare and hotel. We arrived at the hotel around noon and our r..."
- `neg_t_omni_fold3_18` (negative, 89 words, uncalibrated_prob=0.63): "My family has dubbed the Omni in Chicago "Fawlty Towers" because there always seems to be something wrong. This time our room was right above the kitchen and the odor of cooking grease wafted through our bedroom all night long. It smelle..."
- `pos_t_omni_fold3_19` (positive, 88 words, uncalibrated_prob=0.5977): "Got a good deal on a weekend pacage in this Hotel and have to say it is the nicest stay I have had in more than a dozen business trips to Chicago. All rooms are Suites, staff is friendly and professional, Restaurant is out of this world..."
- `pos_t_omni_fold3_02` (positive, 47 words, uncalibrated_prob=0.5868): "I stayed at the Omni with a Band that what in town. The room was amazing. Just walking in, the hotel was gorgeous. I have no complaints. Prompt Room service, Friendly front desk. Many shops, beautiful fountin. Just an all around great ho..."

## Representative False Negatives
- `neg_d_intercontinental_fold5_08` (negative, 116 words, uncalibrated_prob=0.2898): "Recently stayed at the InterContinental Chicago Magnificent Mile and was a little underwhelmed. It's convenient location did not compensate for the fact that the property is very old and definitely in need of some updating and renovating..."
- `neg_d_hardrock_fold2_03` (negative, 231 words, uncalibrated_prob=0.3156): "I would not reccomend staying at the Hard Rock Hotel Chicago if you want a good deal and a good nights sleep. I stayed at the Hard Rock Hotel Chicago for two nights this past July. I had a select king city view room. The room was dark, w..."
- `neg_d_intercontinental_fold5_06` (negative, 131 words, uncalibrated_prob=0.3399): "Problems started when I booked the InterContinental Chicago online at the hotel's site, and got a server error. Somehow I managed to get my reservation, and wish I had looked elsewhere on this great Chicago street, filled with plenty of..."
- `neg_d_intercontinental_fold5_05` (negative, 405 words, uncalibrated_prob=0.3446): "My wife and I were excited to visit and shop at Chicago's Magnificent Mile on Michigan Ave. We chose the Intercontinental Hotel for it's reputation and location. Man oh man, were we disappointed. The check in was smooth enough even thoug..."
- `neg_d_hardrock_fold2_15` (negative, 68 words, uncalibrated_prob=0.4112): "For 250 dollars, cheapest room available at the Hard Rock Hotel Chicago, you would assume you would have access to wifi. Yet, that was not the case. I was told I "could have had" internet if I had booked through the site, which I didnt...."

## Interpretation & Model Limitations
- Bag-of-words/bigram TF-IDF relies on surface lexical cues (e.g., first-person pronouns, generic superlatives, or spatial descriptions) rather than deep semantic coherence.
- Truthful reviews that use emphatic praise, dramatic storytelling, or broad hotel-experience wording can resemble crowdsourced deceptive texts (false positives).
- Deceptive reviews that mimic factual room/location details or restrain hyperbole can bypass surface n-gram weights (false negatives).
- Because Ott v1.4 is a controlled crowdsourced corpus covering 20 Chicago hotels, lexical weights reflect MTurk vs TripAdvisor/travel-site writing styles and do not directly measure real-world Yelp or e-commerce fraud.

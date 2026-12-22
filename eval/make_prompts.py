"""The evaluation set: 60 prompts written by the group, none taken from a training source.

Six tasks, ten prompts each:
  qa_ur, qa_en      short factual or reasoning questions (with a reference answer)
  sum_ur, sum_en    summarise a short passage in the passage's language
  tr_en_ur, tr_ur_en  translate one sentence (with a reference translation)

`lang` is the language the answer should be in.

    python eval/make_prompts.py     # rewrites eval/prompts.jsonl
"""
import json
from pathlib import Path

QA_UR = [
    ("پاکستان کا دارالحکومت کون سا شہر ہے؟", "اسلام آباد"),
    ("پانی کا کیمیائی فارمولا کیا ہے؟", "H2O"),
    ("علامہ اقبال کو کس لقب سے یاد کیا جاتا ہے؟", "شاعرِ مشرق"),
    ("ایک ہفتے میں کتنے دن ہوتے ہیں؟", "سات"),
    ("سورج کس سمت سے نکلتا ہے؟", "مشرق"),
    ("اگر ایک قلم کی قیمت 20 روپے ہے تو 5 قلموں کی قیمت کتنی ہوگی؟", "100 روپے"),
    ("دنیا کا سب سے بڑا سمندر کون سا ہے؟", "بحرالکاہل"),
    ("پودے اپنی خوراک کس عمل سے بناتے ہیں؟", "ضیائی تالیف (فوٹو سنتھیسز)"),
    ("پاکستان کس سال آزاد ہوا؟", "1947"),
    ("صحت مند رہنے کے لیے دو اہم عادات بتائیں۔", "مثلاً متوازن غذا اور باقاعدہ ورزش"),
]
QA_EN = [
    ("What is the capital of France?", "Paris"),
    ("How many continents are there on Earth?", "Seven"),
    ("What gas do humans need to breathe in to survive?", "Oxygen"),
    ("If a train travels 60 km in one hour, how far does it travel in 3 hours?", "180 km"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the boiling point of water at sea level in degrees Celsius?", "100"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the largest mammal in the world?", "The blue whale"),
    ("Name two primary colours.", "Any two of red, blue, yellow"),
    ("Why do we see lightning before we hear thunder?", "Light travels much faster than sound"),
]
SUM_UR = [
    "لاہور پاکستان کا دوسرا سب سے بڑا شہر ہے اور صوبہ پنجاب کا دارالحکومت ہے۔ یہ شہر اپنی تاریخی عمارتوں، باغات اور کھانوں کی وجہ سے مشہور ہے۔ بادشاہی مسجد، شاہی قلعہ اور شالامار باغ یہاں کے اہم تاریخی مقامات ہیں۔ ہر سال لاکھوں سیاح اس شہر کو دیکھنے آتے ہیں۔",
    "موسمیاتی تبدیلی دنیا بھر کے لیے ایک بڑا مسئلہ بن چکی ہے۔ زمین کا درجہ حرارت بڑھنے سے گلیشیئر تیزی سے پگھل رہے ہیں اور سمندر کی سطح بلند ہو رہی ہے۔ پاکستان میں حالیہ برسوں میں شدید سیلاب آئے جن سے لاکھوں لوگ متاثر ہوئے۔ ماہرین کا کہنا ہے کہ درخت لگانا اور صاف توانائی کا استعمال اس مسئلے کو کم کر سکتا ہے۔",
    "کرکٹ پاکستان کا سب سے مقبول کھیل ہے۔ پاکستان نے 1992 میں عمران خان کی قیادت میں ورلڈ کپ جیتا تھا۔ ملک کے ہر گلی محلے میں بچے کرکٹ کھیلتے نظر آتے ہیں۔ قومی ٹیم کے میچ کے دن لوگ اپنے کام چھوڑ کر ٹی وی کے سامنے بیٹھ جاتے ہیں۔",
    "موبائل فون نے ہماری زندگی کو بہت بدل دیا ہے۔ اب ہم گھر بیٹھے خریداری کر سکتے ہیں، بل ادا کر سکتے ہیں اور دنیا بھر کی خبریں پڑھ سکتے ہیں۔ تاہم اس کا زیادہ استعمال آنکھوں اور نیند کے لیے نقصان دہ ہے۔ ڈاکٹر مشورہ دیتے ہیں کہ سونے سے ایک گھنٹہ پہلے فون کا استعمال بند کر دینا چاہیے۔",
    "تعلیم کسی بھی قوم کی ترقی کی بنیاد ہے۔ جن ملکوں نے تعلیم پر زیادہ خرچ کیا وہ آج معاشی طور پر مضبوط ہیں۔ پاکستان میں اب بھی لاکھوں بچے اسکول نہیں جاتے۔ حکومت اور معاشرے دونوں کو مل کر ہر بچے کو اسکول تک پہنچانا ہوگا۔",
    "شہد کی مکھیاں پھولوں سے رس جمع کر کے شہد بناتی ہیں۔ ایک چھتے میں ہزاروں مکھیاں مل کر کام کرتی ہیں اور ہر مکھی کا اپنا کام مقرر ہوتا ہے۔ یہ مکھیاں فصلوں کی زیرگی میں بھی اہم کردار ادا کرتی ہیں۔ اگر مکھیاں ختم ہو جائیں تو بہت سی فصلوں کی پیداوار کم ہو جائے گی۔",
    "کراچی میں کل رات شدید بارش ہوئی جس سے شہر کی کئی سڑکیں پانی میں ڈوب گئیں۔ کئی علاقوں میں بجلی بارہ گھنٹے سے زیادہ بند رہی۔ انتظامیہ نے نشیبی علاقوں سے پانی نکالنے کا کام شروع کر دیا ہے۔ محکمہ موسمیات نے اگلے دو دن مزید بارش کی پیش گوئی کی ہے۔",
    "ورزش جسم اور دماغ دونوں کے لیے مفید ہے۔ روزانہ تیس منٹ کی چہل قدمی دل کی بیماریوں کا خطرہ کم کرتی ہے۔ ورزش سے ذہنی دباؤ بھی کم ہوتا ہے اور نیند بہتر آتی ہے۔ ماہرین کہتے ہیں کہ ورزش کو روزمرہ معمول کا حصہ بنانا چاہیے۔",
    "چائے پاکستان میں سب سے زیادہ پیا جانے والا مشروب ہے۔ مہمان کی تواضع چائے کے بغیر ادھوری سمجھی جاتی ہے۔ پاکستان اپنی ضرورت کی زیادہ تر چائے دوسرے ملکوں سے منگواتا ہے جس پر ہر سال اربوں روپے خرچ ہوتے ہیں۔ اب مانسہرہ کے علاقے میں چائے کی کاشت بڑھانے کی کوشش کی جا رہی ہے۔",
    "مصنوعی ذہانت آج کل ہر شعبے میں استعمال ہو رہی ہے۔ ڈاکٹر اس کی مدد سے بیماریوں کی تشخیص کرتے ہیں اور کسان فصلوں کی نگرانی کرتے ہیں۔ کچھ لوگوں کو خدشہ ہے کہ اس سے نوکریاں کم ہو جائیں گی۔ ماہرین کے مطابق نئی مہارتیں سیکھنا اس تبدیلی کا بہترین جواب ہے۔",
]
SUM_EN = [
    "The Amazon rainforest is the largest tropical rainforest in the world. It covers parts of nine countries and is home to millions of species of plants and animals. The forest absorbs large amounts of carbon dioxide, which helps slow climate change. However, farming and logging are destroying large areas of it every year.",
    "Regular reading has many benefits. It improves vocabulary, strengthens concentration and reduces stress. Studies show that children who read for pleasure do better at school in every subject, not only in language. Experts recommend reading for at least twenty minutes a day.",
    "Electric cars are becoming more popular around the world. They produce no exhaust fumes and are cheaper to run than petrol cars. However, they are still expensive to buy, and charging stations are hard to find in many places. Governments are offering tax cuts to encourage people to switch.",
    "The city council has announced a plan to build a new public library in the town centre. The building will have a children's section, study rooms and free internet. Construction will begin in March and is expected to take two years. The project will cost about five million dollars.",
    "Sleep is essential for good health. During sleep the body repairs itself and the brain stores new memories. Adults need seven to nine hours of sleep each night, but many get less. Lack of sleep is linked to heart disease, weight gain and poor concentration.",
    "Honey never spoils if it is stored properly. Archaeologists have found pots of honey in ancient Egyptian tombs that were still safe to eat after three thousand years. Honey lasts so long because it contains very little water and is naturally acidic, so bacteria cannot grow in it.",
    "Remote work grew rapidly after 2020. Many employees enjoy the flexibility and the time saved on travel. Companies save money on office space. On the other hand, some workers feel lonely, and managers find it harder to build team spirit. Many firms now use a mix of home and office days.",
    "The Indus River is the longest river in Pakistan. It begins in Tibet, flows through the length of the country and empties into the Arabian Sea. Most of Pakistan's farmland depends on its water. One of the world's oldest civilisations grew up along its banks about five thousand years ago.",
    "Plastic waste is a growing problem for the oceans. Every year millions of tonnes of plastic end up in the sea, where it harms fish, birds and turtles. Plastic takes hundreds of years to break down. Many countries have now banned single-use plastic bags to reduce the damage.",
    "Football is the most popular sport in the world, played by more than 250 million people. The World Cup is held every four years and is watched by billions. The game needs very little equipment, which is one reason it is played in almost every country, rich or poor.",
]
TR_EN_UR = [
    ("I go to school every day.", "میں ہر روز اسکول جاتا ہوں۔"),
    ("The weather is very pleasant today.", "آج موسم بہت خوشگوار ہے۔"),
    ("Please give me a glass of water.", "براہ کرم مجھے ایک گلاس پانی دیں۔"),
    ("My mother cooks delicious food.", "میری والدہ مزیدار کھانا پکاتی ہیں۔"),
    ("Knowledge is the greatest wealth.", "علم سب سے بڑی دولت ہے۔"),
    ("We should respect our elders.", "ہمیں اپنے بڑوں کی عزت کرنی چاہیے۔"),
    ("The train arrived two hours late.", "ٹرین دو گھنٹے تاخیر سے پہنچی۔"),
    ("She wants to become a doctor.", "وہ ڈاکٹر بننا چاہتی ہے۔"),
    ("Hard work is the key to success.", "محنت کامیابی کی کنجی ہے۔"),
    ("Where is the nearest hospital?", "قریب ترین ہسپتال کہاں ہے؟"),
]
TR_UR_EN = [
    ("مجھے کتابیں پڑھنا بہت پسند ہے۔", "I like reading books very much."),
    ("وہ کل لاہور جائے گا۔", "He will go to Lahore tomorrow."),
    ("یہ میرا بہترین دوست ہے۔", "This is my best friend."),
    ("بازار میں بہت بھیڑ تھی۔", "The market was very crowded."),
    ("وقت کسی کا انتظار نہیں کرتا۔", "Time waits for no one."),
    ("بچے باغ میں کھیل رہے ہیں۔", "The children are playing in the garden."),
    ("آپ کا نام کیا ہے؟", "What is your name?"),
    ("سچ بولنا اچھی عادت ہے۔", "Telling the truth is a good habit."),
    ("ہم نے رات کا کھانا ساتھ کھایا۔", "We ate dinner together."),
    ("اس سال سردی بہت زیادہ ہے۔", "It is very cold this year."),
]

rows = []


def add(task, lang, prompt, reference=None):
    rows.append({"id": f"{task}-{sum(r['task'] == task for r in rows) + 1:02d}", "task": task,
                 "lang": lang, "prompt": prompt, "reference": reference})


for q, a in QA_UR:
    add("qa_ur", "ur", q, a)
for q, a in QA_EN:
    add("qa_en", "en", q, a)
for p in SUM_UR:
    add("sum_ur", "ur", "درج ذیل عبارت کا خلاصہ ایک یا دو جملوں میں لکھیں:\n\n" + p)
for p in SUM_EN:
    add("sum_en", "en", "Summarise the following passage in one or two sentences:\n\n" + p)
for en, ur in TR_EN_UR:
    add("tr_en_ur", "ur", "Translate into Urdu: " + en, ur)
for ur, en in TR_UR_EN:
    add("tr_ur_en", "en", "اس جملے کا انگریزی میں ترجمہ کریں: " + ur, en)

out = Path(__file__).with_name("prompts.jsonl")
out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
print(len(rows), "prompts ->", out)

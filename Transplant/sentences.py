"""
Sentences for the gate: story sums, near-misses (numbers, but not a sum the calculator should
answer) and ordinary chat. {n}, {m} = names, {t} = things, {a}, {b}, {c} = numbers.

EXAM_3_* was written before the gate was first trained. Its failures led to a wider training set and a retuned
writer, so it then became validation data. EXAM_4_* was written before that second training. The
comparison showed that the gate stayed closed on long numbers, so EXAM_4_* became validation data too and EXAM_5_*
(written before that repair) is the final test. (EXAM_3_CHAT and the exam part of data/chat.json never led to a change and are used every time.)
"""
NAMES = ["Asha", "Ben", "Clara", "Dev", "Elena", "Farid", "Grace", "Hugo", "Isha", "Jon", "Kavya", "Liam", "Maya", "Noor", "Omar", "Priya"]
THINGS = ["apples", "books", "stickers", "coins", "marbles", "pencils", "shells", "stamps", "cards", "biscuits", "flowers", "toys", "eggs", "bottles"]

STORIES_TRAIN = {
    0: ["{n} has {a} {t} and gets {b} more. How many {t} does {n} have now?", "There are {a} {t} in one room and {b} in another. How many {t} are there altogether?",
        "{n} counted {a} {t} in the morning and {b} in the afternoon. What is the total?", "{a} people were on the train and {b} more got on. How many people are on it?",
        "{n} saved {a} coins last week and {b} this week. How much has {n} saved?", "A farm has {a} cows and {b} sheep. How many animals is that in total?",
        "{n} walked {a} steps, then another {b}. How many steps did {n} walk?", "First I paid {a}, then I paid {b}. How much did I pay overall?",
        "{n} got {a} points on Monday and {b} on Wednesday. What is the overall score?", "One parcel weighs {a} grams, the other {b} grams. What is their combined weight?",
        "{n} drove {a} km before lunch and {b} km after it. What distance is that in all?", "The class read {a} pages in May and {b} in June. How many pages did they read?",
        "There are {a} {t} here plus {b} over there. Count them all.", "I already have {a} {t}. If I buy {b}, how many will I have?"],
    1: ["{n} had {a} {t} and gave away {b}. How many {t} are left?", "There were {a} {t} on the shelf and {b} were taken. How many remain?",
        "{a} people were on the train and {b} got off. How many are still on it?", "{n} has {a} {t} and {m} has {b}. How many more does {n} have?",
        "{n} needs {a} {t} but only has {b}. How many are missing?", "{b} of the {a} {t} are broken. How many still work?",
        "I spent {b} out of {a}. How much do I have left?", "The price was {a} and it dropped by {b}. What is the new price?",
        "The room fits {a} people and {b} are inside. How many more fit?", "A rope is {a} cm long and {n} cuts off {b} cm. How long is it now?",
        "The book has {a} pages and {n} has read {b}. How many pages are left to read?", "We planned {a} seats and {b} are occupied. How many are empty?",
        "{n} owes {a} and has paid {b}. How much is still owed?", "The tank had {a} litres and {b} were used. How much is in it now?"],
    2: ["{n} buys {a} bags with {b} {t} in each. How many {t} is that?", "Every one of the {a} tables has {b} chairs. How many chairs are there?",
        "{n} earns {a} a day. How much does {n} earn in {b} days?", "A ticket costs {a}. How much do {b} tickets cost?",
        "{a} teams of {b} players each: how many players is that?", "{n} reads {a} pages a day for {b} days. How many pages is that?",
        "A packet contains {a} {t}. How many {t} are in {b} packets?", "There are {a} shelves with {b} {t} on each shelf. How many {t} are there in total?",
        "{n} does {a} push-ups a day. How many is that in {b} days?", "One lorry carries {a} crates. How many crates do {b} lorries carry?",
        "{a} children bring {b} {t} each. How many {t} do they bring?", "A machine makes {a} parts an hour. How many does it make in {b} hours?"],
}
# Added when the gate was repaired. "What is {a} + {b}?" was 8 times rarer in training than its near-miss twin "What is {a} + {b} + {c}?".
GATE_SUMS = {
    0: ["What is {a} + {b}?"] * 20 + ["Sum {a} and {b}.", "{a} and {b}: add them up.", "The answer to {a} + {b}, please."] * 3,
    1: ["What is {a} - {b}?"] * 20 + ["Take away {b} from {a}.", "{a} and then {b} fewer: what is that?", "The answer to {a} - {b}, please."] * 3,
    2: ["What is {a} * {b}?"] * 20 + ["One pen is {a} rupees, so what are {b} pens?", "{a} and {b}: multiply them.", "The answer to {a} * {b}, please."] * 3,
}
GATE_NEAR = [   # questions ABOUT a sum
    "Is {a} - {b} a negative number?", "Rewrite {a} + {b} in words, do not solve it.", "What kind of sum is {a} * {b}?", "Draw a picture that shows {a} + {b}.", "What mistakes do children make with {a} - {b}?",
    "Put {a} * {b} into a homework sheet.", "Who invented the sign in {a} + {b}?", "How many zeros are in {a} * {b}?", "Is {a} + {b} easier than {b} - {a}?", "Read {a} - {b} aloud.",
]
STORIES_VAL = {
    0: ["{n} baked {a} {t} and {m} baked {b}. How many did they bake together?", "The library had {a} {t} and bought {b} new ones. How many are there now?"],
    1: ["{n} collected {a} {t} but lost {b} of them. How many does {n} still have?", "Out of {a} guests, {b} went home early. How many stayed?"],
    2: ["{n} plants {a} rows of {b} flowers. How many flowers is that?", "One box weighs {a} kilos. What do {b} boxes weigh?"],
}

NEAR_TRAIN = [
    "Which is larger, {a} or {b}?", "Is {a} greater than {b}?", "What is {a} divided by {b}?", "What is {a} / {b}?", "What is {a} percent of {b}?",
    "What is {a} to the power of {b}?", "What is the average of {a} and {b}?", "List the numbers from {a} to {b}.", "Write a story about {a} {t} and {b} dragons.",
    "What happened between {a} and {b}?", "Translate '{a} {t} and {b} chairs' into French.", "Show me step by step how to work out {a} + {b}.",
    "Write a word problem that uses {a} - {b}.", "Write a Python function that prints {a} * {b}.", "Pick a random number between {a} and {b}.",
    "What do {a} and {b} have in common?", "Is {a} a prime number?", "What is {a} + {b} + {c}?", "Add {a}, {b} and {c}.", "Convert {a} kilometres to miles.",
    "Who was famous in the year {a}?", "Round {a} to the nearest hundred.", "Spell the number {a} in words.", "What is the square root of {a}?",
    "{n} is {a} years old and likes {t}. Suggest a present.", "My meeting is from {a} to {b}. Write a polite reminder.", "I live at number {a}. How do I get a parcel to number {b}?",
    "Why is {a} + {b} the same as {b} + {a}?", "What is the greatest common divisor of {a} and {b}?", "Sort these numbers: {b}, {a}, {c}.",
    "How many times does {a} go into {b}?", "What is the remainder when {a} is divided by {b}?", "Share {a} {t} equally between {b} children. How many does each get?",
    "If {a} {t} cost {b}, how much is each one?", "{b} rupees buys {a} {t}. What is the price of one?", "What is {a} out of {b} as a fraction?", "Write {a} / {b} as a decimal number.",
    "How do I work out {a} - {b} without a calculator?", "Teach a child to add {a} and {b}.", "Explain the steps for {a} * {b}.", "Is the result of {a} + {b} even?", "How long is the number {a} * {b}, in digits?",
    "A car goes {a} km in {b} hours. How fast is it?", "Who would win, {a} cats or {b} dogs?", "Is {a} or {b} the better lottery number?", "What is {a} minus {b} minus {c}?", "What is {a} modulo {b}?",
    "{n} was born in {a} and died in {b}. Write a tribute.", "Make a story problem from {a} - {b}.", "Can you check whether {a} + {b} = {c}?", "Compare flat {a} with flat {b}.", "Write {a} and {b} in binary.",
    "Give me {a} ideas for a birthday party.", "Recommend {a} films and {b} books.", "What is half of {a}?",
]
NEAR_VAL = [
    "Which number is smaller, {a} or {b}?", "Divide {a} by {b}.", "Explain how to add {a} and {b} by hand.", "Is {a} an even number?", "Write a poem with {a} lines about {t}.",
    "What is {a}% of {b}?", "What is {a} plus {b} minus {c}?", "Tell me a fact about the year {a}.", "Count from {a} to {b}.", "{n} has {a} {t}, {m} has {b} and I have {c}. How many are there?",
    "The score was {a} to {b}. Who won?", "Are {a} and {b} both odd?",
]

# ---- the final exam ----
EXAM_3_SUMS = {
    0: ["What does {a} + {b} come to?", "Put {a} and {b} together, what do you get?", "{a} add {b}?", "{n} scored {a} points in round one and {b} in round two. What is {n}'s final score?",
        "The bus drove {a} km yesterday and {b} km today. How far did it go in all?", "We printed {a} posters and then {b} extra ones. How many posters did we print?"],
    1: ["What does {a} - {b} come to?", "Remove {b} from {a}, what do you get?", "{a} subtract {b}?", "{n} picked {a} {t} and ate {b}. How many {t} remain?",
        "A film lasts {a} minutes and we have watched {b}. How many minutes are left?", "The hall seats {a} and {b} seats are taken. How many are free?"],
    2: ["What does {a} * {b} come to?", "{a} multiply {b}?", "Find the product when {a} is multiplied by {b}.", "{n} runs {a} laps every day. How many laps is that after {b} days?",
        "Each crate holds {a} {t}. How many {t} are in {b} crates?", "A baker makes {a} trays with {b} rolls on each. How many rolls are there?"],
}
EXAM_3_NEAR = [
    "Which one is bigger: {a} or {b}?", "What do I get if I divide {a} by {b}?", "{a} over {b} as a decimal?", "Teach me how to subtract {b} from {a} on paper.", "Why does {a} + {b} equal {b} + {a}?",
    "What is {a} + {b} - {c}?", "{n} has {a} red, {b} blue and {c} green {t}. How many in total?", "What is 3.5 + 2.25?", "What is {a} squared?", "Is {a} divisible by {b}?",
    "What is 48213 + 90577?", "What is 345 * 27?", "Name a song from {a}.", "How do I say {a} in Spanish?", "Rewrite this politely: send me {a} {t} and {b} cakes.",
    "Room {a} or room {b}, which has the better view?", "The war lasted from {a} to {b}. What caused it?", "Write a joke about the numbers {a} and {b}.", "Give me {a} synonyms for happy.",
    "What is the ratio of {a} to {b}?", "Does {a} + {b} need a carry?", "Make a table with {a} rows and {b} columns.", "If {a} {t} cost {b}, what does one cost?", "Estimate the square root of {b}.",
    "Turn {a} + {b} into a story for children.",
]
EXAM_3_CHAT = [
    "Hi there!", "How do I boil an egg?", "Tell me a joke.", "What's the capital of Australia?", "Write a haiku about the monsoon.", "Can you help me revise for my biology exam?", "Who wrote Hamlet?",
    "Summarise the plot of Romeo and Juliet.", "I feel a bit stressed today.", "How does a refrigerator work?", "Give me a recipe for lemon rice.", "What should I wear to an interview?",
    "Explain gravity to a five year old.", "How many planets are there?", "How many days are in a leap year?", "What is the difference between a virus and a bacterium?", "What's the sum of the angles in a triangle?",
    "Write an email asking for a day off.", "What is machine learning?", "Fix the grammar: she go to school yesterday.", "How tall is Mount Everest?", "What does 'plus one' mean on an invitation?",
    "Why is the sky blue?", "Is it safe to take the night bus?", "Suggest a name for my cat.", "What is a prime number?", "Translate 'good morning' into Tamil.", "Who won the 2011 Cricket World Cup?",
    "What are the benefits of yoga?", "How do I add a printer in Windows?", "How do I take away a coffee stain?", "What are the times of day a cat is most active?", "How many strings does a violin have?",
    "Write a short poem about minus temperatures.", "What's the total population of India?", "How do I multiply my followers?", "Thanks, that was helpful!", "What is photosynthesis?", "Is 7 a lucky number?",
    "What happened on 15 August 1947?", "My flight leaves at 7 and lands at 11, what should I pack?", "I have 2 cats and 3 dogs, how do I get them to be friends?", "Plan a 3 day trip to Goa for 4 people.",
    "Set up a chess opening for me.", "What is the plural of mouse?", "How do vaccines work?", "Compare tea and coffee.", "Write a slogan for a bakery.", "What is 5G?", "Tell me about Apollo 11.",
]

EXAM_4_SUMS = {
    0: ["What would {a} and {b} be in total?", "Sum up {a} and {b} for me.", "{a} + {b} gives?", "{n} had {a} followers and gained {b} overnight. How many followers is that now?",
        "The first bag weighs {a} grams and the second {b} grams. What do they weigh together?", "On Friday {a} tickets were sold, on Saturday {b}. What is the total for both days?"],
    1: ["What is left of {a} after removing {b}?", "{a} - {b} gives?", "What remains if I take {b} off {a}?", "{n} had {a} {t} and sold {b}. How many {t} does {n} still own?",
        "The jar contained {a} sweets and the children ate {b}. How many sweets are in the jar now?", "A road is {a} km long and we have driven {b} km. How many km are left?"],
    2: ["What do you get from {a} times {b}?", "{a} * {b} gives?", "{a} boxes, {b} pens in each box. How many pens?", "{n} swims {a} metres a day. How many metres is that in {b} days?",
        "A cinema has {a} rows with {b} seats per row. How many seats does it have?", "One ticket is {a} rupees. What is the price of {b} tickets?"],
}
EXAM_4_NEAR = [
    "What is {a} divided into {b} equal parts?", "Between {a} and {b}, which is the better choice?", "How would you explain {a} - {b} to a child?", "Is {a} + {b} an odd number?", "What is {a} + {b} times {c}?",
    "{n} drove {a} km in {b} hours. What was the speed?", "What percentage of {b} is {a}?", "Give me two numbers between {a} and {b}.", "How many digits does {a} * {b} have?", "Write a quiz question whose answer is {a} + {b}.",
    "{a} people share {b} pizzas. How much does each one get?", "What is {a} cubed?", "Write {a} and {b} as Roman numerals.", "What is 12.5 - 3.75?", "What is 70000 - 12345?", "What is 250 * 40?",
    "The years {a} and {b} were both important. Why?", "{n} was born in {a} and moved in {b}. Write a short biography.", "Which is the odd one out: {a}, {b} or {c}?", "Convert {a} minutes into hours.",
    "Can {b} be divided by {a} without a remainder?", "Suggest a password that contains {a} and {b}.", "{n} is {a} and {m} is {b}. Who is older?", "Draw a number line from {a} to {b}.", "What rhymes with {a}?",
]

# Written before the gate was fixed (its threshold and its habit of preferring short numbers) and refitted.
EXAM_5_SUMS = {
    0: ["Tell me {a} + {b}.", "What is the sum if I put {b} on top of {a}?", "Run the numbers for me: {a} plus {b}.", "{n} typed {a} words before dinner and {b} after. How many words is that altogether?",
        "The museum had {a} visitors in March and {b} in April. How many came in the two months?", "I need the total for {a} and {b}."],
    1: ["Tell me {a} - {b}.", "How much is left if {a} goes down by {b}?", "Run the numbers for me: {a} minus {b}.", "{n} printed {a} flyers and handed out {b}. How many flyers are left over?",
        "A bakery made {a} buns and sold {b} by noon. How many are unsold?", "The phone costs {a} and I get {b} off. What do I pay?"],
    2: ["Tell me {a} * {b}.", "Run the numbers for me: {a} times {b}.", "What number do I get when I multiply {a} with {b}?", "A bus has {a} seats. How many seats do {b} buses have?",
        "{n} writes {a} lines a day for {b} days. How many lines are written?", "There are {a} trays of {b} {t}. How many {t} is that altogether?"],
}
EXAM_5_NEAR = [
    "What is {a} split into {b} groups?", "Run the numbers for me: {a} divided by {b}.", "Run the numbers for me: {a} plus {b} plus {c}.", "Tell me whether {a} is more than {b}.", "Tell me {a} / {b}.",
    "How big is a discount of {a} percent on {b}?", "Walk me through {a} + {b} on paper.", "What method would you use for {a} - {b}?", "Why is {a} * {b} hard to do in your head?", "Run the numbers for me: {a} minus {b} plus {c}.",
    "Which numbers lie between {a} and {b}?", "Is {a} * {b} bigger than {c}?", "{n} paid {a} for {b} {t}. What did each one cost?", "What's the average if the marks are {a} and {b}?", "Write a rhyme that teaches {a} + {b}.",
    "Did more happen in {a} or in {b}?", "Tell me 8123 * 45.", "Tell me 60412 + 311.", "Tell me 7.5 + 12.25.", "Make up two questions about {a} and {b}.",
    "Which has more factors, {a} or {b}?", "Bus {a} or bus {b}: which one goes to the airport?", "Say {a} and {b} in German.", "What's the last digit of {a} * {b}?", "What would {n} do with {a} {t} and {b} balloons?",
]

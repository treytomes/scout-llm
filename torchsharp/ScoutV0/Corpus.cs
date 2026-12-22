// Corpus.cs — the short in-memory corpus ScoutV0 trains on.
//
// Scout's Module 0 is the "linguistic foundation" stage: the model learns
// grammar, syntax and compositional structure before it learns anything
// conversational. The Python implementation trains that stage on TinyStories
// (src/server/config.py:84 — MODEL_TINYSTORIES).
//
// ScoutV0 is a miniature of that: a few dozen short scenes written in a
// deliberately narrow register, so that a short CPU run can show the
// transformer actually learning structure rather than memorising noise.
//
// The vocabulary is intentionally small (roughly 200 distinct word types), which
// means the model can drive the loss down from ln(32000) ≈ 10.4 to a couple of
// nats in a few hundred steps on a laptop.
//
// IMPORTANT — the shape of the data matters more than its size.
// Each passage is a *multi-sentence scene* and the EOS marker only appears at
// the very end of a passage. That mirrors the real corpus, where the
// normalizers emit "...\n</s>" (src/server/corpus/normalizers/
// dataset_normalizer.py:3) — the end of a document, not the end of a sentence.
// If every passage were a single sentence, the model would learn
// "period => EOS" and stop after one clause, which is what an earlier draft of
// this file did.

using System;
using System.Collections.Generic;
using System.Linq;

namespace ScoutV0
{
    public static class Corpus
    {
        /// <summary>
        /// The scenes. Each is two to four linked sentences.
        /// </summary>
        public static readonly string[] Passages =
        {
            "The cat sat on the mat and watched the door. It waited there for a long time. Nothing came, and it fell asleep.",
            "The dog ran across the yard and into the house. The boy was glad to see him. He opened the door wide and the dog ran in.",
            "A small bird sat on the branch and began to sing. The song was short and sweet. Then it flew away over the water.",
            "The old tree stood at the edge of the field. It had stood there for a hundred years. The boy liked to sit under it and read.",
            "The girl walked to the river and looked at the water. It was cold and clear. She sat down on the bank and stayed a while.",
            "The boy held the book and read it by the window. The light was soft. He read the same page twice before he looked up.",
            "Rain fell all night on the small house. The family slept by the fire. In the morning the sun came and the road was wet.",
            "The fire burned low in the hearth. She put another log on it. The room filled with light and warm air.",
            "She found a letter under the door. It had no name on it. She read it twice and then sat down and thought.",
            "He waited by the window until the rain stopped. The street was quiet. A single bird walked along the wall.",
            "The mother opened the door and called the boy. He came in from the garden. His hands were covered in dirt.",
            "The father carried the wood to the fire. It was cold outside. The children sat near the flame and told each other stories.",
            "The sun came up over the hill and the road was quiet. Nobody walked it yet. The old woman opened her gate and looked out.",
            "The moon was bright and the stars were many. The boy came out of the house and stood in the yard. He did not go far.",
            "A cloud passed over the sun and the field went soft. The sheep stood still. Then the light came back.",
            "The bread was warm and the family ate it together. Nobody spoke for a while. It was a good meal.",
            "The friend waited at the gate until the bell rang. The other one was late. She stayed and waited anyway.",
            "The ball rolled under the bed and the child laughed. He reached for it and pulled out a small wooden horse.",
            "The flower opened in the morning and closed at night. The girl watched it every day. She wanted to see it open again.",
            "The name was written on the door in soft letters. The girl read it twice. She did not know the name before.",
            "She held the hand of her friend and they walked home. The road was long. They did not talk much, and that was all right.",
            "The song was slow and the room was quiet. Nobody moved. When it ended, the silence stayed for a while.",
            "He thought about the road and the way it went. It went past the tree and down to the water. He had walked it many times.",
            "The time passed and the water rose. It came up over the stones and over the old wood. The boy watched from the bank.",
            "The house was small but the garden was wide. There were rows of beans and a single old apple tree.",
            "The forest was dark and the path was hard to see. He walked slowly and put out his hand for the branches.",
            "The boat came back to the shore at dawn. The old man was asleep in it. The boy woke him and they walked up together.",
            "The stone was cold in her hand. It was smooth and grey. She put it back on the wall where she had found it.",
            "The lamp lit the table and the book waited there. She sat down and opened it to the first page.",
            "The child slept and the mother sat beside the bed. She did not read. She just watched him breathe for a while.",
            "Every morning the farmer walked to the field. He always took the same path. The gate was cold under his hand.",
            "The road was long and the horse was slow. They did not speak. The hills went by and the light changed.",
            "She asked a question and the boy answered it. He did not know the answer at first. Then he thought, and he told her.",
            "He laughed and she laughed with him. It was a good sound in the empty room. Then they went back to work.",
            "The bird flew away over the water. The girl watched until she could not see it any more.",
            "The girl sang a song and the boy listened. He knew the words but did not join in.",
            "The mother gave the child some bread. He took it in both hands. She watched him eat it and smiled.",
            "The father read the letter and put it away. He did not say anything. The mother looked at him and understood.",
            "A bright light came from the small house. It was the lamp by the door. Somebody was still awake.",
            "The wind was cold and the door was closed. Inside it was warm. They sat and drank something hot.",
            "The boy climbed the tree and looked at the river. From up there the water looked very still.",
            "The cat came in from the rain and slept by the fire. It shook itself once and then lay down.",
            "She put the book down and looked at the door. Nobody had knocked. She waited, and nobody came.",
            "The old man walked slowly to the river. He sat on the same stone. The water had gone down since last week.",
            "The garden was full of small bright flowers. The girl picked none of them. She just walked through and looked.",
            "They found a way through the dark wood. It was narrow, and the branches came close. At the end of it was a field.",
            "The water was cold and clear in the morning. The stones at the bottom were white and round.",
            "He heard a sound outside and opened the door. It was only the wind in the tree. He stood there a moment.",
            "The night was quiet and the stars were many. The house was the only light for a long way.",
            "The little house sat alone beside the road. The gate needed painting. The garden had gone back to the grass.",
            "She wanted to know the name of the song. The boy said he did not know. They asked the old man, and he told them.",
            "The dog followed the boy all the way home. It stopped at the gate and waited to be let in.",
            "The bird sat on the hand and did not move. It stayed there for a long time. Then it was gone.",
            "A new road opened through the field. Nobody had used it before. They walked along it and saw the house from the other side.",
            "The boy smiled and the girl smiled back. Nothing was said for a while, and it did not need to be.",
            "The sun went down behind the hill. The light went with it. The water turned grey and then dark.",
            "The mother waited and the father came home. He had been out longer than he said. She did not ask.",
            "The fire was warm and the room was quiet. The old man told them about the river and about his father.",
            "She held the letter and did not read it. She put it in the drawer and closed the drawer.",
            "The old tree stood in the garden like a friend. The girl put a bench under it in the spring.",
            "The rain came again and the river rose. It was not much, but it covered the flat stone by the bank.",
            "The child found a stone beside the path. It had a mark on it. He carried it home in his pocket.",
            "He looked at the water for a long time. The light went out of it. Something moved under the surface.",
            "The bell rang and the children went inside. The garden was empty. The gate was left open.",
            "The cat watched the bird and did not move. The bird knew it was being watched. It stayed anyway.",
            "The road went down to the water and stopped there. At the end of it was a small stone house.",
            "A quiet house stood at the end of the lane. The gate was open and the garden was long and unmade.",
            "The family sat together in the warm room. The lamp was low. They talked about the summer.",
            "The dog barked once and then lay down. Nothing was there. The boy shut the door and went back to bed.",
            "The girl ran to the tree and climbed it. From the top she could see the whole road and the roof of the house.",
            "The song ended and the room was still. The lamp ticked. Somebody got up and closed the door quietly.",
            "He put the lamp down and looked out. The lane was white with frost. There was nobody on it.",
            "The bread was on the table and the fire was lit. They ate and nobody wanted to leave the room.",
            "A bright morning came over the quiet field. The dew was still on the grass. The boy went out to work.",
            "She asked the bird where the river went. It flew in a circle and came back. She never found out.",
            "The boy had never seen the sea before. It was bigger than he thought, and it did not stop.",
            "The water held the light of the moon. A path of it lay across the surface, and the boy walked beside it.",
            "The old road wound through the dark wood. It was the way his grandfather had always gone.",
            "They walked home together under the stars. They talked about the sea. Neither of them had been.",
            "The mother sang a song to the little child. It was the same one every night. The child knew how it went.",
            "The cat waited at the door until it opened. Then it walked in and went straight to the fire.",
            "He learned the name of every bird in the garden. There were eleven. He could tell them apart by the sound.",
            "The door was open and the light was on. He stood outside for a while before he went in.",
            "The wind moved the leaves of the old tree. The sound of it was the same as the sea, but nearer.",
            "The girl held the warm stone in her hand. It had been in the sun all day. She did not want to put it down.",
            "A new day came and the work began again. The same fence, the same field, the same walk to the gate.",
        };

        /// <summary>
        /// Join the passages into one continuous training stream.
        ///
        /// Each passage is terminated by the EOS marker, and passages are
        /// separated by a newline — the same shape the real corpus normalizers
        /// produce ("...\n" + EOS at the end of a document).
        /// </summary>
        public static string AsSingleStream(string eosToken = "</s>")
        {
            return string.Join("\n", Passages.Select(p => p + eosToken)) + "\n";
        }

        /// <summary>
        /// A short prompt for each inference probe. Each is an exact prefix of
        /// one of the passages above, so a well-trained model should continue
        /// it verbatim.
        /// </summary>
        public static readonly string[] Prompts =
        {
            "The cat sat on the mat",
            "The girl walked to the river and",
            "The mother opened the door and",
            "In the morning the",
            "The old tree stood",
        };
    }
}

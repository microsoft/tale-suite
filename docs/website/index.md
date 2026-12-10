---
layout: default
title: TALES
description: Text Adventure Learning Environment Suite
---
<div class="headlines">
    <div>
        <h3>Synthetic worlds are saturated; long-horizon Jericho is not</h3>
        <p>Top agents score <strong>96.3–100%</strong> on the four synthetic frameworks but at most <strong>24.9%</strong> on the 54 human-written Jericho games within 100 moves, where a walkthrough reaches 58.2%.</p>
    </div>
    <div>
        <h3>Leaked information inflates text-game scores</h3>
        <p>Qwen3-8B scores <strong>39%</strong> on TextWorld when the prompt lists the admissible actions, as verl-agent's does, and <strong>18%</strong> with TALES, which gives it nothing but the game.</p>
    </div>
    <div>
        <h3>Five times the moves nearly triples the score</h3>
        <p>With 500 moves, gpt-6-astra climbs from 24.9% to <strong>66.9%</strong> on Jericho, still short of the walkthrough's 95.8%. In 29 of the 54 games, no gpt-6-astra seed reaches the maximum score.</p>
    </div>
    <div>
        <h3>Three atomic competencies, each with a recognizable failure</h3>
        <p>Agents repeat refused commands (Rule Learning), act on things that aren't there (Situated Awareness) and wander until the moves run out (Strategic Action). Replaying all <strong>47,022</strong> trajectories against the game's own state flags the first two automatically.</p>
    </div>
</div>
<div class="tab-container">
    <div class="tabs">
        <button class="tab-button active" onclick="openTab(event, 'tab6')">Leaderboard</button>
        <button class="tab-button" onclick="openTab(event, 'tab1')"><strong><em>TALES</em></strong></button>
        <button class="tab-button" onclick="openTab(event, 'tab4')">Environments</button>
        <button class="tab-button" onclick="openTab(event, 'tab3')">Scores By Framework</button>
        <button class="tab-button" onclick="openTab(event, 'tab2')">Scores By Game</button>
    </div>

<div id="tab1" class="tab-content">
    <!-- Content for main tab without nested tabs -->
     <div class="abstract-container">
    <p class="abstract-tagline">Abstract</p>
    <p>While Large Language Models (LLMs) are increasingly deployed as agents to complete complex real-world tasks, assessing their baseline agentic capabilities remains challenging.
    Many existing benchmarks for LLM agents require the model to operate through structured interfaces that sit one layer removed from natural language, making it difficult to distinguish failures of interface interpretation from genuine limitations in agentic capability.
    Because they rely entirely on grounded, natural-language interaction, text-adventure games serve as a prime sandbox for evaluating these capabilities.
    However, current implementations in popular benchmarks obscure performance through the leakage of privileged information or through scaffolding modifications to the tasks themselves.
    To solve this, we introduce <strong><em>TALES</em></strong>, a diverse collection of synthetic and human-written text-adventure games, presented in their canonical forms, designed to evaluate baseline agentic competencies in progressively more challenging environments.
    We present results over a range of LLMs, open- and closed-weight; evaluate when and where current models fail as agents; and perform a qualitative analysis of top agents to identify key failure modes.
    Despite an impressive showing on synthetic games, even the top LLM-driven agents fail to achieve 25% on games designed for human enjoyment within 100 steps.</p>
</div>
    <!-- <video controls autoplay muted loop width="100%" poster="assets/figs/figure1_eric.png">
        <source src="assets/videos/figure1v4.mp4" type="video/mp4">
        <img src="assets/figs/figure1_eric.png" alt="figure1" />
        Your browser does not support the video tag.
    </video> -->
    <img src="assets/figs/figure1_eric.png" alt="figure1" />
    <p id="main-description">Example of a gameplay trajectory presenting the conversation between the game engine and an agent. We additionally fabricate the internal thinking of the agent to demonstrate the agentic competency at each step. Here, the agent made a rule learning mistake in failing to account for the environment feedback, which further caused the generation of a sub-optimal action.</p>
    <div class="abstract-container">
    <p class="abstract-tagline">Cite TALES</p>
<pre><code>{% raw %}@inproceedings{cui2026tales,
  title     = {{TALES}: Text Adventure Learning Environment Suite},
  author    = {Cui, Christopher Zhang and Yuan, Xingdi and Xiao, Ziang and Ammanabrolu, Prithviraj and C{\^o}t{\'e}, Marc-Alexandre},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems, Track on Evaluations and Datasets},
  year      = {2026}
}{% endraw %}</code></pre>
    </div>
</div>

<div id="tab2" class="tab-content">
<!-- Nested tabs for tab2 -->
<div class="nested-tabs">
    <button class="nested-tab-button active" onclick="openNestedTab(event, 'tab2-subtab1')">TextWorld</button>
    <button class="nested-tab-button" onclick="openNestedTab(event, 'tab2-subtab2')">TextWorld Express</button>
    <button class="nested-tab-button" onclick="openNestedTab(event, 'tab2-subtab3')">ALFWorld</button>
    <button class="nested-tab-button" onclick="openNestedTab(event, 'tab2-subtab4')">ScienceWorld</button>
    <button class="nested-tab-button" onclick="openNestedTab(event, 'tab2-subtab5')">Jericho</button>
</div>

<div id="tab2-subtab1" class="nested-tab-content active">
    <h2 id="tw_all_games">Scores for all TextWorld games for Top 10 models</h2>
    <p><img src="assets/figs/textworld_all_games.png" alt="tw_allgames chart" /></p>
</div>

<div id="tab2-subtab2" class="nested-tab-content">
    <h2 id="twx_all_games">Scores for all TextWorld Express games for Top 10 models</h2>
    <p><img src="assets/figs/textworld_express_all_games.png" alt="twx_allgames chart" /></p>
</div>

<div id="tab2-subtab3" class="nested-tab-content">
    <h2 id="alfworld_all_games">Scores for all ALFWorld games for Top 10 models</h2>
    <p><img src="assets/figs/alfworld_all_games.png" alt="alfw_allgames chart" /></p>
</div>

<div id="tab2-subtab4" class="nested-tab-content">
    <h2 id="scienceworld_all_games">Scores for all ScienceWorld games for Top 10 models</h2>
    <p><img src="assets/figs/scienceworld_all_games.png" alt="sciencew_allgames chart" /></p>
</div>

<div id="tab2-subtab5" class="nested-tab-content">
    <h2 id="jericho_all_games">Scores for all Jericho games for Top 10 models</h2>
    <p><img src="assets/figs/jericho_all_games.png" alt="jericho_allgames chart" /></p>
</div>
</div>

<div id="tab3" class="tab-content">
    <!-- Insert Tab 3 content here -->
    <h2>Breakdown of scores per framework</h2>
    <p><img src="assets/figs/all_framework_scores.png" alt="fws chart" /></p>
</div>

<div id="tab4" class="tab-content">
<p>TALES has 122 games across five frameworks. The four synthetic frameworks were created for training embodied AI agents; Jericho's games were written for people.</p>
<div class="responsive-table">
<table class="model-scores">
    <thead>
    <tr><th></th><th>TextWorld</th><th>TextWorld Express</th><th>ALFWorld</th><th>ScienceWorld</th><th>Jericho</th></tr>
    </thead>
    <tbody>
    <tr><td># Games</td><td>10</td><td>16</td><td>12</td><td>30</td><td>54</td></tr>
    <tr><td>Avg. walkthrough steps</td><td>13.70</td><td>33.06</td><td>5.83</td><td>41.67</td><td>87.15</td></tr>
    <tr><td>Informative feedback</td><td>✓</td><td>✓</td><td>✗</td><td>✓</td><td>✓</td></tr>
    <tr><td>Intermediate rewards</td><td>✓</td><td>✓</td><td>✗</td><td>✓</td><td>✓</td></tr>
    <tr><td>Nearest-neighbor parser</td><td>✓</td><td>✗</td><td>✗</td><td>✓</td><td>✓</td></tr>
    <tr><td>Dead states</td><td>✓</td><td>✓</td><td>✗</td><td>✓</td><td>✓</td></tr>
    </tbody>
</table>
</div>
<p>Informative feedback: when an action fails, specific details about the failure's nature are returned. Nearest-neighbor parser: the environment understands similar action phrases to mean the same thing. Dead states: actions can prevent completing the task until a reset.</p>
<p class="citation-notice">Please consider citing the original work!</p>
    <div class="nested-tabs">
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab4-subtab1')">TextWorld</button>
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab4-subtab2')">TextWorld Express</button>
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab4-subtab3')">ALFWorld</button>
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab4-subtab4')">ScienceWorld</button>
        <button class="nested-tab-button active" onclick="openNestedTab(event, 'tab4-subtab5')">Jericho</button>
    </div>

<div id="tab4-subtab1" class="nested-tab-content">
    <div class="environment-container">
        <p class="environment-tagline">
            <a href="https://github.com/microsoft/TextWorld">TextWorld</a>
            <button class="cite-button" onclick="copyTextToClipboard('textworld-citation', event)">
    <i class="fa fa-copy"></i>
</button>
            <span id="textworld-citation" style="display: none;">@Article{cote18textworld,
  author = {Marc-Alexandre C\^ot\'e and
            \'Akos K\'ad\'ar and
            Xingdi Yuan and
            Ben Kybartas and
            Tavian Barnes and
            Emery Fine and
            James Moore and
            Ruo Yu Tao and
            Matthew Hausknecht and
            Layla El Asri and
            Mahmoud Adada and
            Wendy Tay and
            Adam Trischler},
  title = {TextWorld: A Learning Environment for Text-based Games},
  journal = {CoRR},
  volume = {abs/1806.11532},
  year = {2018}
}</span>
        </p>
        <div class="environment-image-container">
        <img class="environment-image" src="assets/figs/textworld_image.png" alt="tw image" />
        </div>
        <p>TextWorld is a framework originally designed for training agents with Reinforcement Learning on text-based games. It can generate synthetic text-adventure games of varying complexity. In TALES, we integrate the "CookingWorld" games that were used as part of the <a href="https://competitions.codalab.org/competitions/21557">NeurIPS 2018 Competition</a>. The task involves following a recipe that requires finding ingredients and processing them according to said recipe. We selected one game per difficulty ranging from level 1 (with one location and a recipe of 1 ingredient) to level 10 (having 12 locations and a recipe with 3 ingredients). For all difficulties, the player receives 1 point after completing sub-goals related to the task in the game. Difficulty level 1 can be solved in 7 moves with a max score of 3, while level 10 requires 44 moves with a max score of 11.</p>
    </div>
</div>

<div id="tab4-subtab2" class="nested-tab-content">
    <div class="environment-container">
        <p class="environment-tagline"><a href="https://github.com/cognitiveailab/TextWorldExpress">TextWorld Express</a>
        <button class="cite-button" onclick="copyTextToClipboard('textworld_express-citation', event)">
    <i class="fa fa-copy"></i>
</button>
            <span id="textworld_express-citation" style="display: none;">@article{jansen2022textworldexpress,
  url = {https://arxiv.org/abs/2208.01174},
  author = {Jansen, Peter A. and Côté, Marc-Alexandre},
  title = {TextWorldExpress: Simulating Text Games at One Million Steps Per Second},
  journal = {arXiv},
  year = {2022},
}</span></p>
        <div class="environment-image-container">
        <img class="environment-image" src="assets/figs/simon_says_chatgpt.png" alt="twx image" style="width: 50%;" />
        <figcaption class="image-caption">Simon Says. Image generated by GPT-4o.</figcaption>
    </div>
        <p>TextWorld Express is a highly optimized re-implementation of many TextWorld game scenarios that runs approximately three orders of magnitudes faster compared to the TextWorld counterparts.
        While token throughput is the major speed bottleneck in many LLM-based applications, we opt to use TextWorld Express over TextWorld for the performance improvement where applicable.

        While significantly faster, an arguable drawback of using TextWorld Express over TextWorld is also in its stricter parser.
        TextWorld Express simplifies its parser for speed and thus does not allow for nearest-neighbor action phrases.</p>
        <p>With TALES, we also introduce a new TextWorld Express game, Simon Says, as a diagnostic entry point. The basic Simon Says gives the agent an action to repeat at each turn, while Simon Says with Memory lists the actions to follow at the start of the game. Both award a point for every correct action, and the game restarts if any action is wrong or out of order. The average score over all Simon Says games has a Pearson correlation of 0.79 with the score on the whole of TALES.</p>
    </div>
</div>

<div id="tab4-subtab3" class="nested-tab-content">
    <div class="environment-container">
        <p class="environment-tagline"><a href="https://alfworld.github.io/">ALFWorld</a>
        <button class="cite-button" onclick="copyTextToClipboard('alfworld-citation', event)">
    <i class="fa fa-copy"></i>
</button>
            <span id="alfworld-citation" style="display: none;">@inproceedings{ALFWorld20,
  title ={ALFWorld: Aligning Text and Embodied
           Environments for Interactive Learning},
  author={Mohit Shridhar and Xingdi Yuan and
          Marc-Alexandre C\^ot\'e and Yonatan Bisk and
          Adam Trischler and Matthew Hausknecht},
  booktitle = {Proceedings of the International Conference on Learning Representations (ICLR)},
  year = {2021},
  url = {https://arxiv.org/abs/2010.03768},
}</span>
</p>
        <div class="environment-image-container">
        <img class="environment-image" src="assets/figs/alfworld_image.png" alt="alfworld image" style="width: 70%;" />
        <figcaption class="image-caption">For TALES, we only make use of the text modality.</figcaption>
    </div>
        <p>ALFWorld is a multi-modal framework combining complementary visual and textual observations, where agents are asked to navigate and perform tasks in a household setting. All tasks provide only a terminal reward of 1 upon task completion. For <strong><em>TALES</em></strong>, we only use its textual modality as it has become the standard in the LLM literature when evaluated on.</p>

        <p>The ALFWorld environments are unique in their lack of informative feedback.
        Where other environments have a predefined error message relating to the type of error, whether it is due to the parser not recognizing the command or the action not being possible, ALFWorld has only one error message in the form of 'Nothing happened'.
        In the original ALFWorld framework, the visual component compensates for the insufficient text feedback. However, this lack of detailed information significantly increases the difficulty for agents that rely solely on text-based interactions.
        This difficulty is compounded upon by the limitation that an agent in ALFWorld can only hold one object at a time. </p>
    </div>
</div>

<div id="tab4-subtab4" class="nested-tab-content">
    <div class="environment-container">
        <p class="environment-tagline"><a href="https://github.com/allenai/ScienceWorld">ScienceWorld</a>
        <button class="cite-button" onclick="copyTextToClipboard('scienceworld-citation', event)">
    <i class="fa fa-copy"></i>
</button>
            <span id="scienceworld-citation" style="display: none;">@misc{scienceworld2022,
    title={ScienceWorld: Is your Agent Smarter than a 5th Grader?},
    author={Ruoyao Wang and Peter Jansen and Marc-Alexandre C{\^o}t{\'e} and Prithviraj Ammanabrolu},
    year={2022},
    eprint={2203.07540},
    archivePrefix={arXiv},
    primaryClass={cs.CL},
    url={https://arxiv.org/abs/2203.07540}
}</span></p>
<div class="environment-image-container">
        <img class="environment-image" src="assets/figs/scienceworld_image.png" alt="scienceworld image" style="width: 70%;" />
    </div>
        <p>ScienceWorld is a framework focused on the completion of elementary-level science curriculum tasks.
        Notably for many of its tasks, ScienceWorld emulates an open-world setting where the player can complete the task in different ways that do not follow one expected trajectory.
        When it comes to heating objects, this part of the task can be completed by either the oven in the kitchen or the blast furnace in the workshop.
        Similarly, ScienceWorld also allows the player the freedom to reset the game on command.
        This is especially important as a number of ScienceWorld games have dead states where it is no longer possible to complete the assigned task in that play-through.</p>
    </div>
</div>

<div id="tab4-subtab5" class="nested-tab-content active">
    <div class="environment-container">
        <p class="environment-tagline"><a href="https://github.com/microsoft/jericho">Jericho</a>
        <button class="cite-button" onclick="copyTextToClipboard('jericho-citation', event)">
    <i class="fa fa-copy"></i>
</button>
            <span id="jericho-citation" style="display: none;">@article{hausknecht2020interactive,
  title={Interactive fiction games: A colossal adventure},
  author={Hausknecht, Matthew and Ammanabrolu, Prithviraj and C{\^o}t{\'e}, Marc-Alexandre and Yuan, Xingdi},
  journal={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={34},
  number={05},
  year={2020},
  month={Apr.},
  pages={7903-7910}
}</span></p>
<div class="environment-image-container">
        <img class="environment-image" src="assets/figs/jericho_image.png" alt="jericho image" style="width: 70%;" />
    </div>
        <p>Jericho is a suite of 54 human-written, interactive fiction games.
        We consider Jericho to be the most difficult framework due to the length and complexity of many of the games. Some can be completed within 17 steps while some others require over 500 steps.
        Those games also cover an extremely wide range of genres and styles and lack the consistency of many other text-game environment suites designed for evaluating agents.
        For example, '9:05' follows the morning of an ordinary office worker where 'Anchorhead' is a Lovecraftian Horror Story.</p>
    </div>
    <div class="iframe-container">
        <p>Below is an interactive version of Zork I, one of the classic text adventure games available in the Jericho suite:</p>
        <iframe src="https://iplayif.com/?story=https%3A%2F%2Fgithub.com%2FBYU-PCCL%2Fz-machine-games%2Fraw%2Frefs%2Fheads%2Fmaster%2Fjericho-game-suite%2Fzork1.z5" width="100%" height="600px" frameborder="0" title="Play Zork I"></iframe>
        <p><em>Try it yourself! Type commands like "look", "inventory", or "go north" to interact with the game.</em></p>
    </div>
</div>
</div>

<div id="tab6" class="tab-content active">
    <!-- Insert Tab 5 content here -->
    <p>Scores of all 76 configurations at 100 steps, from the paper's Appendix A. The graphs in the other tabs show the top 10. All scores are percentages.</p>

    <div class="nested-tabs">
        <button class="nested-tab-button active" onclick="openNestedTab(event, 'tab6-subtab1')">Overview</button>
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab6-subtab2')">Per Framework</button>
        <button class="nested-tab-button" onclick="openNestedTab(event, 'tab6-subtab3')">Jericho at 500 Steps <span class="tab-badge">gpt-6-astra · claude-opus-5.5</span></button>
    </div>

<div id="tab6-subtab1" class="nested-tab-content active">
    <div class="responsive-table simplified-table-container">
        {% include simple_table.md %}
    </div>
</div>

<div id="tab6-subtab2" class="nested-tab-content">
    <div class="responsive-table">
        {% include table.md %}
    </div>
</div>

<div id="tab6-subtab3" class="nested-tab-content">
    <p>The two strongest models at the time of writing, run on all 54 Jericho games for 500 steps over 5 seeds with maximum reasoning effort.</p>
    <div class="responsive-table simplified-table-container">
<div class="table-container">
<table class="model-scores simplified-scores">
    <thead>
    <tr>
        <th>Model</th>
        <th>Jericho, 100 Steps</th>
        <th>Jericho, 500 Steps</th>
    </tr>
    </thead>
    <tbody>
    <tr>
        <td><strong>gpt-6-astra</strong></td>
        <td>24.9%</td>
        <td>66.9%</td>
    </tr>
    <tr>
        <td><strong>claude-opus-5.5</strong></td>
        <td>20.0%</td>
        <td>57.0%</td>
    </tr>
    <tr>
        <td><em>Walkthrough</em></td>
        <td>58.2%</td>
        <td>95.8%</td>
    </tr>
    </tbody>
</table>
</div>
    </div>
</div>
<p>* Submits each action through an action tool. † One seed; all other configurations have 5 seeds. (1024): reasoning capped at 1024 tokens; (thinking), (low), (medium), (high): reasoning effort.</p>
</div>

</div>
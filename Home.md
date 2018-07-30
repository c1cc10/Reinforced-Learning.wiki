````>>> mio.start()``

	   |   |
	 ---------
	   |   |
	 ---------
	   |   |
Do you require the first move? (y/n): n``

	 0.062486504301285634 | 0.06395588233874772 | 0.048361084404590304
	 ---------------
	 0.06293897736968394 | 0.9727257130124703 | 0.05693806892319138
	 ---------------
	 0.05941858117176456 | 0.05802939843966862 | 0.06311206492489879

	   |   |
	 ---------
	   | X |
	 ---------
	   |   |
Where will you move? (0 - 8):1
Fine...

	   | O |
	 ---------
	   | X |
	 ---------
	   |   |

	 0.3917145860369785 | 0.0 | 0.9807996082131796
	 ---------------
	 0.38631898314658103 | 0.0 | 0.2955826693344209
	 ---------------
	 0.33606619975409957 | 0.19354876854846992 | 0.2952388387887668

	   | O | X
	 ---------
	   | X |
	 ---------
	   |   |
Where will you move? (0 - 8):6
Fine...

	   | O | X
	 ---------
	   | X |
	 ---------
	 O |   |

	 0.3255367842752627 | 0.0 | 0.0
	 ---------------
	 0.2845759793980349 | 0.0 | 0.9999999587676258
	 ---------------
	 0.0 | 0.17600000000000002 | 0.25599999991555755

	   | O | X
	 ---------
	   | X | X
	 ---------
	 O |   |
Where will you move? (0 - 8):3
Fine...

	   | O | X
	 ---------
	 O | X | X
	 ---------
	 O |   |

	 0.5 | 0.0 | 0.0
	 ---------------
	 0.0 | 0.0 | 0.0
	 ---------------
	 0.0 | 0.5 | 1.0

	   | O | X
	 ---------
	 O | X | X
	 ---------
	 O |   | X
As I predicted, human, I am triumphant once more.
Proof that computers are superior to humans in all regards.

Oooook, what is this? That’s my _Reinforced Learning_ super base project performing. It’s been trained against another self by playing 10000 times. And it learned. Without any prior knowledge of the environment it was going to live in, it found a way to achieve its goal: winning.

No, come again: what’s this? That’s a simple project inspired by the first chapter of “Reinforced Learning: an introduction” by Richard S. Sutton and Andrew G. Barto. Earnestly: that’s what I understood about what Dr Sutton wrote. 
So what he wrote? Well, here we are talking about an AI that uses “> temporal-difference learning method , so called because its changes are based on a difference, V (St+1)−V (St), between estimates at two successive times”. Basically dr. Sutton describes one system that can learn by estimating two consecutive action and experience from their differences. 
We’re talking Tic-Tac-Toe, here, not rocket science, still there can be some overlapping, can’t it? Of course it can! 

In that chapter one, the authors focus on describing which features cut apart Reinforced Learning by other sort of AI. He makes very clear that “> It is distinguished from other computational approaches by its emphasis on learning by an agent from direct interaction with its environment, without requiring exemplary supervision or complete models of the environment”. To better clarify the subject, he introduces an example: tic-tac-toe player.

These are the rule, which are good for any RL approach as well: 
1. no prior model of the environment
1. specific goal to achieve
1. one value function to measure long term achievements
1. exploitation and exploration

Wow, it’s so interesting… And it becomes even better after Dr Sutton describes one simple little function that would the trick: make one application able to learn how to win playing tic-tac-toe.
Ok, a little slow down here just to get into some detail: of course two good players are going to draw the game every time. So we make our program to go for a win or keep it as it lost the game. That has some side effects I’m going to touch later on, do not forget. 
Back on tracks: let’s get again on this equation, as it’s been described in the book:

V (St) ← V (St) + α [V (St+1) - V (St)]
It  reads like this: What we’ve done (V (St) ) is as good as the difference between what we’ve done and we’re going to doV ((St+1)), multiplied for a little value (α).So if what we’ve done and what we’re gonna do are both good things, meaning they can lead us to results, then our action is getting a better evaluation. Else, it’s going to loose points in esteem, 

So I needed to nail this concept somehow and my best option in these cases is to code it down as watch it in action!

I got this (https://stackoverflow.com/questions/22285833/python-tic-tac-toe-game) python code that implemented a basic player, no learning at all. I ripped it apart and used everything I could in terms of internal structures and display, but aside that I re-wrote it from scratch. Ok you can run at the code here: https://github.com/c1cc10/Reinforced-Learning, but you’d better finish reading this before. Whatever, your call. 
So we have this computer player which saves each Board status during the game and at the same time assigns to each free square on the board a value, that represent its chance to win by signing just there. You see, we start from a 0.50 value (ie 50% of winning chance) and we then refine it by using the above equation. Every time the player has got a new board status, it checks if it has been there before. If not, it guesses a 0.50 value all over the free squares and random chooses one. Else, it usually goes greedy, which means it chooses biggest value on the board and chalks it. Some time, though, it takes the risk of an explorative move, which means it’s not giving a damn about values and just tries something random, to see where it gets. As said before, that’s how RL is supposed to work: you can converge to zero your need for exploration, bu still you can’t give it up because otherwise you got stick in the best moves you got, without any chance of discovering better ones by trial-and-error.
So now reading again the log lines at the very beginning of this article starts to make sense already. 
Ah yeah, I almost forgot! Those lines are the game log after computer has played against itself for 10000 times. That’s how it learnt. Instead this game was played against me (barely human being).
As I said before, draws and losses are equally bad for the AI, so it struggles to win. Playing again and again it became reckless and it never defends: it always attack. Maybe in time it will adjust so to stop its opponent while trying to win. That I can’t say (and that’s awesome that even I, who wrote it, can’t predict its evolution), but sure as hell the AI developed some nice trap modes and all it needs to win is on little mistake, like my answering first move in the exampled game. the AI developed a smart liking for the so called fork moves, that are the ones 

“learning method algorithms that gradually reach the correct answer through successive approximations “
in computer class we primarely set three states:
root_state: initial board state. This is from where Computer and Human both start. It’s Computer memorised boards tree’s root. 
actual_state: this is a link to the actual board Computer state. It’s like an index into the boards tree Computer stores in its memory. The more we go down from root to leaf, this state is the one telling us which board we are currently playing.
next_state: it’s the board state Computer retrieves from its memory, if any, on which Computer estimates its next move. If Computer can’t find this board in its memory of already played games, then it becomes a new board state.
each one can have children (an array of states), board (an array representing the board at this state), value (which is the action value so far for each square)
First of all we set the exploration will to False, then we copy the current board state (which is an array of 9 positions: one for each square on the board. We try to retrieve current state (the one with opponent’s move on it and related move values in free squares. If we can’t find any previously played state, then we create a new one, set its squares value to 0.50 (equals 50% of chance to win) and we append it to current_state children array.
we randomise and check if Computer has to exploit or it can explore. In the latter case, it just randomises its move choosing amongst the valid ones and returns (remember: no value calculation on exploring moves!). Else, we set basic winning chance to 50% (value = 0.50) and look into next_state values seeking for a better value. We basically run for the max value in it. 
Once done, we check if the value of the chosen move is higher then 0.50. If not, we can either have a new board, in which case we randomly choose next move, or we can have lower values in every square, so we choose the higher values possible amongst the ones recorded in the board. At the end of the move, Computer evaluate by using Sutton’s algorithm explained above and the Game switches turn. 
The problem at hand consisted in leaning the inverse kinematics function constrained to small displacements of the end effector position and given an initial configuration instead. 
More formally, let TODO complete the formalism 

This is a well known problem in robotics, more specifically it is a specific, constrained version, of the general differential inverse kinematics problem. If the task space spans only in the position of the end effector - and not on the orientation - we can compute the analytic Jacobian (when possible!) and obtain the following relation: 

TODO add the relation and the subsequent differential one

For small displacements of the end effector we have our exact problem

Which, however, is not easily solved analytically if not for specific cases where the structure of the robot grants a closed form solution or in general for those in which the inverse jacobian (whether analytic or geometric) can be obtained. Difficult cases to solve include, for example, redundant robots, with a number of joints strictly greater than the task space dimension. In such cases there surely are areas where the number is solutions is infinite and so are the number of possible joint velocities that can be applied to obtain the desired end effector velocity. 

Truth be told, redundant cases are difficult to learn for machine learning models as well. Even though we can hope, for example, that a reasonably crafted neural network will approximate any non linear function (TODO Look for where this is said on the slides), the clear and not so implicit assumption is that what we are trying to learn is in fact a function. In our case, it is clear that such an assumption may not hold.

What follows, then, is my personal attempt at solving this problem. 

---

The rest of the report is structured as follows; 

- The next section will introduce the tools used, both hardware and software. The main metrics for evaluating performance are also mentioned, along with a brief description of the use of AI;
- Section three specifies the angle at which the problem was tackled along with the main questions that I was trying to answer;
- Section four contains a description of each (main) experiment carried out: more specifically, each subsection deals with one particular model, along with hyperparameter tuning and main findings; 
- Section five draws the final conclusions, pointing both at other ways the problem may have been explored and at the mistakes that were made in the pursuit of solving the problem.


All computations have been done with a GeForce 5060 Laptop GPU and a Ryzen 7 16 cores 5GHz processor (TODO verify this data). To be specific, the laptop used is a Lenovo LOQ 15 2025, with 32GB of DDR5 memory; the operating system used was Ubuntu 24.04 LTS. 

As for the datasets, I used mainly the first one of each category, namely reacherX-Y-1 with X 3,4,6 and Y being train and test. Another dataset was collected directly from the given simulation in Gazebo/ROS for the planar robot only. Observing the structure of the dataset, it seems like much of the reachable workspace was sampled for the training and test sets. All used datasets have been analyzed using seaborn, a (TODO what is seaborn?) which is discussed in more detail in the software subsection. Taking the planar robot train set as an example, we can see that there's only one small region which was sampled less frequently. From the same figure we can also se that x and q1 are slightly negatively correlated, whereas the rest of the pairs are not. Looking at the distribution of each joint angle, we see instead that the majority of samples were collected at the positive upper bound of each joint, namely pi and 1.8 radians for q1, q2 and q3 respectively. When training different models for each partition of the joint space (see sect TODO), this will have significant effects on the R2 scores obtained (TODO fact check this looking at the moe results). Finally, as for the distribution of all dqs, the imbalance that can be seen on Fig TODO will also be evident when looking at the scatter plots of each model, which all struggle at recognising zero joint velocity (more on sect TODO). A similar discussion can be made for the other datasets, for which diagrams are given in the repository folder. 

---

USE OF AI 

The creation of the first draft of python scripts for model training and testing was aided by generative artificial models, namely Gemini by Google. The contribution of the model was prominent for the first prototypes of codes and functions, while the final scripts have all been restructured and rewritten manually; while this has undoubtedly allowed me to test ideas quickly, it ultimately slowed the research process as a whole and caused various mistakes which will be discussed in sect TODO

Some sources, specifically those that discussed joint space partitioning and physics informed loss, were discovered through the use of Perplexity AI. Compared to code generation models, Perplexity can be more properly defined as a research assistant than a substitute to the subject per se. This, of course, 